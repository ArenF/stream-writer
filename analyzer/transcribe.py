import json
import re
import subprocess
import time
import wave
from pathlib import Path

from .common import dirs, fmt_clock, read_json, resolve, tool, write_json


def chunk_name(i):
    return f"chunk_{i:02}.wav"

SPECIAL_ID = 50257


def is_special(tok):
    t = tok["text"]
    return tok.get("id", 0) >= SPECIAL_ID or t.startswith("[_") or (t.startswith("<|") and t.endswith("|>"))


VAD_RE = re.compile(r"start\s*=\s*([\d.]+),\s*end\s*=\s*([\d.]+)")
SENT_END = re.compile(r"[.?!]$")


def detect_speech(cfg, wav):
    t = cfg["transcribe"]
    vm = resolve(t["vad_model"])
    if not vm.exists():
        raise SystemExit(f"VAD 모델 파일이 없어요: {vm}")
    cmd = [tool(cfg, "vad_cli"), "-f", wav, "-vm", vm, "-t", t["threads"],
           "-vt", t["vad_threshold"], "-vsd", t["vad_min_silence_ms"], "-vp", t["vad_speech_pad_ms"]]
    r = subprocess.run([str(c) for c in cmd], capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"VAD 실행 실패 (종료 코드 {r.returncode})")
    text = r.stdout.decode("utf-8", errors="replace")
    return [(float(a) / 100, float(b) / 100) for a, b in VAD_RE.findall(text)]


def build_speech_wav(src, dst, regions, gap):
    mapping, pos = [], 0.0
    with wave.open(str(src), "rb") as r:
        params = r.getparams()
        sr, width = r.getframerate(), r.getsampwidth() * r.getnchannels()
        silence = b"\x00" * int(gap * sr) * width
        with wave.open(str(dst), "wb") as w:
            w.setparams(params)
            for i, (a, b) in enumerate(regions):
                fa, fb = int(a * sr), min(int(b * sr), r.getnframes())
                if fb <= fa:
                    continue
                if mapping:
                    w.writeframes(silence)
                    pos += len(silence) / width / sr
                r.setpos(fa)
                w.writeframes(r.readframes(fb - fa))
                length = (fb - fa) / sr
                mapping.append((round(pos, 3), round(pos + length, 3), round(fa / sr, 3)))
                pos += length
    return mapping


def map_word(start, end, mapping):
    best, best_ov = None, 0.0
    for k, (cs, ce, _) in enumerate(mapping):
        ov = min(end, ce) - max(start, cs)
        if ov > best_ov:
            best, best_ov = k, ov
    if best is None:
        best = next((k for k, (cs, _, _) in enumerate(mapping) if cs >= start), len(mapping) - 1)
    cs, ce, os_ = mapping[best]
    s = min(max(start, cs), ce)
    e = min(max(end, s), ce)
    return os_ + (s - cs), os_ + (e - cs)


def run_whisper(cfg, wav, out_base, log_path):
    t = cfg["transcribe"]
    model = resolve(t["model"])
    if not model.exists():
        raise SystemExit(f"모델 파일이 없어요: {model}")
    cmd = [tool(cfg, "whisper_cli"),
           "-m", model, "-f", wav, "-l", t["language"],
           "-t", t["threads"], "-bs", t["beam_size"], "-bo", t["best_of"],
           "-mc", t["max_context"], "-nth", t["no_speech_thold"],
           "-ojf", "-of", out_base, "-np"]
    if t.get("dtw_preset"):
        cmd += ["-dtw", t["dtw_preset"], "-nfa"]
    if t["initial_prompt"]:
        cmd += ["--prompt", t["initial_prompt"]]
    r = subprocess.run([str(c) for c in cmd], capture_output=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(r.stderr + b"\n" + r.stdout)
    jpath = Path(str(out_base) + ".json")
    if r.returncode != 0 or not jpath.exists():
        raise SystemExit(f"whisper.cpp 실행 실패 (종료 코드 {r.returncode}). 로그: {log_path}")
    data = json.loads(jpath.read_bytes().decode("utf-8", errors="surrogateescape"))
    jpath.unlink()
    return data


def token_times(seg):
    toks = [k for k in seg.get("tokens", []) if not is_special(k)]
    if toks and all(k.get("t_dtw", -1) >= 0 for k in toks):
        pts = [k["t_dtw"] / 100 for k in toks]
        seg_end = seg["offsets"]["to"] / 1000
        out = []
        for i, k in enumerate(toks):
            st = pts[i]
            en = pts[i + 1] if i + 1 < len(pts) else max(seg_end, st)
            out.append((k, st, max(en, st)))
        return out
    return [(k, k["offsets"]["from"] / 1000, k["offsets"]["to"] / 1000) for k in toks]


def parse_words(data):
    words = []
    for s in data.get("transcription", []):
        first = True
        for k, st, en in token_times(s):
            txt = k["text"]
            if first or txt.startswith(" ") or not words:
                words.append({"start": st, "end": en, "word": txt.strip(), "probs": [k["p"]]})
                first = False
            else:
                w = words[-1]
                w["word"] += txt
                w["end"] = en
                w["probs"].append(k["p"])
    out = []
    for w in words:
        if not w["word"]:
            continue
        if not re.search(r"\w", w["word"]) and out:
            out[-1]["word"] += w["word"]
            out[-1]["end"] = max(out[-1]["end"], w["end"])
            continue
        out.append({"start": w["start"], "end": w["end"], "word": w["word"],
                    "prob": sum(w["probs"]) / len(w["probs"])})
    for w in out:
        w["word"] = fix_bytes(w["word"])
    return [w for w in out if w["word"].strip()]


def fix_bytes(text):
    return text.encode("utf-8", "surrogateescape").decode("utf-8", "ignore")


def remap_words(words, mapping):
    out, last = [], 0.0
    for w in words:
        st, en = map_word(w["start"], w["end"], mapping)
        st = max(st, last)
        en = max(en, st)
        last = st
        out.append({**w, "start": round(st, 3), "end": round(en, 3), "prob": round(w["prob"], 3)})
    return out


def build_sentences(words, split_gap, max_len):
    sents, cur = [], []
    for w in words:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            too_long = w["end"] - cur[0]["start"] > max_len
            if gap >= split_gap or SENT_END.search(cur[-1]["word"]) or too_long:
                sents.append(cur)
                cur = []
        cur.append(w)
    if cur:
        sents.append(cur)
    return [{
        "start": s[0]["start"],
        "end": s[-1]["end"],
        "text": " ".join(w["word"] for w in s),
        "avg_prob": round(sum(w["prob"] for w in s) / len(s), 4),
        "words": s,
    } for s in sents]


LOOP_CHARS = re.compile(r"(.{1,4}?)\1{7,}")


def is_loop(seg, max_run=6):
    run, prev = 0, None
    for w in seg.get("words", []):
        key = re.sub(r"[\s.,!?~]+", "", w["word"])
        run = run + 1 if key == prev else 1
        prev = key
        if run >= max_run or LOOP_CHARS.search(w["word"]):
            return True
    return bool(LOOP_CHARS.search(seg["text"].replace(" ", "")))


def loop_spans(segs, duration):
    spans = []
    for i, s in enumerate(segs):
        if not is_loop(s):
            continue
        j = i - 1
        while j >= 0 and is_loop(segs[j]):
            j -= 1
        k = i + 1
        while k < len(segs) and is_loop(segs[k]):
            k += 1
        lo = segs[j]["end"] if j >= 0 else 0.0
        hi = segs[k]["start"] if k < len(segs) else duration
        if spans and lo <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
        else:
            spans.append((lo, hi))
    return spans


def flat_words(segs):
    return [{**w, "fallback": True} if s.get("fallback") else w for s in segs for w in s["words"]]


def transcribe_chunk(cfg, wav, tmp_dir, log_path, base=None):
    t = cfg["transcribe"]
    if base is None:
        base = _transcribe_with_fallback(cfg, wav, tmp_dir, log_path)
    segs, speech = base
    second = t.get("second_model")
    if not second or not segs:
        return segs, speech, None, None
    scfg = {**cfg, "transcribe": {**t, "model": second, "dtw_preset": t.get("second_dtw", "")}}
    sec, _ = _transcribe_once(scfg, wav, tmp_dir / "second", log_path.with_name(log_path.stem + "_second.log"))
    sec = [s for s in sec if not is_loop(s)]
    from .combine import combine_words
    words, stats = combine_words(flat_words(segs), flat_words(sec), t.get("second_insert_prob", 0.9))
    merged = build_sentences(words, t["split_gap"], t["max_sentence_sec"])
    print(f" [합치기: 다른 곳 {stats['diff_spots']}, 보조 모델 선택 "
          f"{stats['picked_second'] + stats['inserted_second']}]", end="", flush=True)
    return merged, speech, {"base": segs, "second": sec}, stats


def _transcribe_with_fallback(cfg, wav, tmp_dir, log_path):
    segs, speech = _transcribe_once(cfg, wav, tmp_dir, log_path)
    t = cfg["transcribe"]
    fb = t.get("fallback_model")
    if not segs or not fb:
        return segs, speech
    with wave.open(str(wav), "rb") as r:
        duration = r.getnframes() / r.getframerate()
    spans = loop_spans(segs, duration)
    if not spans:
        return segs, speech
    from .split import slice_wav
    fcfg = {**cfg, "transcribe": {**t, "model": fb, "dtw_preset": t.get("fallback_dtw", ""),
                                   "fallback_model": ""}}
    pad = t.get("fallback_pad", 30)
    mid = lambda s: (s["start"] + s["end"]) / 2
    for n, (lo, hi) in enumerate(spans):
        a, b = max(0.0, lo - pad), min(duration, hi + pad)
        part = tmp_dir / f"fallback_{n}.wav"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        slice_wav(wav, part, a, b - a)
        new, _ = _transcribe_once(fcfg, part, tmp_dir / "fb", log_path.with_name(log_path.stem + f"_fb{n}.log"))
        part.unlink()
        for s in new:
            s["start"], s["end"] = round(s["start"] + a, 3), round(s["end"] + a, 3)
            s["words"] = [{**w, "start": round(w["start"] + a, 3), "end": round(w["end"] + a, 3)}
                          for w in s["words"]]
            s["fallback"] = True
        new = [s for s in new if lo <= mid(s) <= hi and not is_loop(s)]
        segs = [s for s in segs if not (lo <= mid(s) <= hi)] + new
        segs.sort(key=lambda s: s["start"])
        print(f" [반복 환각 {fmt_clock(lo)}~{fmt_clock(hi)} → 대체 모델로 다시 전사]", end="", flush=True)
    return segs, speech


def _transcribe_once(cfg, wav, tmp_dir, log_path):
    t = cfg["transcribe"]
    with wave.open(str(wav), "rb") as r:
        if r.getnframes() == 0:
            return [], 0.0
    regions = detect_speech(cfg, wav)
    if not regions:
        return [], 0.0
    tmp_dir.mkdir(parents=True, exist_ok=True)
    speech_wav = tmp_dir / "speech.wav"
    mapping = build_speech_wav(wav, speech_wav, regions, t["region_gap"])
    speech_sec = sum(ce - cs for cs, ce, _ in mapping)
    data = run_whisper(cfg, speech_wav, tmp_dir / "raw", log_path)
    speech_wav.unlink()
    words = remap_words(parse_words(data), mapping)
    return build_sentences(words, t["split_gap"], t["max_sentence_sec"]), speech_sec


def run_transcribe(cfg, video, force=False):
    work, _ = dirs(cfg, video)
    mpath = work / "chunks.json"
    if not mpath.exists():
        raise SystemExit("조각이 없어요. 먼저 split을 실행해주세요.")
    manifest = read_json(mpath)
    t = cfg["transcribe"]

    second = Path(t["second_model"]).name if t.get("second_model") else ""
    jobs = []
    for role in manifest["tracks"]:
        for c in manifest["chunks"]:
            wav = work / "audio" / role / chunk_name(c["index"])
            out = work / "transcript" / role / f"chunk_{c['index']:02}.json"
            base = None
            if out.exists() and not force:
                old = read_json(out)
                if old.get("second_model", "") == second and old.get("model") == Path(t["model"]).name:
                    continue
                if old.get("model") == Path(t["model"]).name:
                    segs = old.get("candidates", {}).get("base") or old["segments"]
                    base = (segs, old.get("speech_seconds", 0.0))
            jobs.append((role, c, wav, out, base))

    if not jobs:
        print("모든 조각이 이미 전사돼 있어요.")
        return

    print(f"모델: {Path(t['model']).name}" + (f" + 보조 {second} (합치기)" if second else "")
          + f", 앞 문장 참고: {t['max_context']}")
    reused = sum(1 for j in jobs if j[4] is not None)
    if reused:
        print(f"  (기본 모델 결과 {reused}개 조각은 이전 것을 재사용)")
    total0 = time.time()
    for n, (role, c, wav, out, base) in enumerate(jobs, 1):
        label = f"TRACK {manifest['tracks'][role]}"
        print(f"  [{n}/{len(jobs)}] {label} 조각 {c['index'] + 1} "
              f"({fmt_clock(c['start'])}~{fmt_clock(c['start'] + c['duration'])}) ...", end="", flush=True)
        t0 = time.time()
        segs, speech_sec, cands, stats = transcribe_chunk(cfg, wav, work / "tmp" / role,
                                                          work / "logs" / f"{role}_{out.stem}.log", base)
        el = time.time() - t0
        rec = {
            "source": role,
            "chunk_index": c["index"],
            "chunk_start": c["start"],
            "chunk_duration": c["duration"],
            "speech_seconds": round(speech_sec, 1),
            "model": Path(t["model"]).name,
            "second_model": second if cands else "",
            "language": t["language"],
            "segments": segs,
        }
        if cands:
            rec["combine_stats"] = stats
            rec["candidates"] = cands
        write_json(out, rec)
        speed = c["duration"] / el if el > 0 else 0
        print(f" 말소리 {fmt_clock(speech_sec)}, 문장 {len(segs)}개, {el:.0f}초 (실시간의 {speed:.1f}배)")
    print(f"전사 완료: 총 {fmt_clock(time.time() - total0)}")
