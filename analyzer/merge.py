import math
import re

from .common import dirs, fmt_clock, fmt_srt, read_json, write_json


def owned_range(chunks, i, overlap):
    lo = chunks[i]["start"] + (overlap / 2 if i > 0 else 0.0)
    hi = chunks[i + 1]["start"] + overlap / 2 if i + 1 < len(chunks) else math.inf
    return lo, hi


def is_hallucination(seg, flt):
    text = seg["text"].strip()
    if not text:
        return True
    if any(re.search(p, text) for p in flt["drop_always"]):
        return True
    low_conf = seg.get("avg_prob", 1.0) < flt["min_avg_prob"]
    return low_conf and any(p in text for p in flt["drop_if_low_conf"])


CHAR_REPEAT = re.compile(r"(.{1,4}?)\1{4,}")


def collapse_text(text, keep):
    return CHAR_REPEAT.sub(lambda m: m.group(1) * keep, text)


def collapse_repeats(seg, keep):
    words = seg.get("words")
    if not words:
        new = collapse_text(seg["text"], keep)
        changed = new != seg["text"]
        seg["text"] = new
        return changed
    kept, run_key, run_len = [], None, 0
    for w in words:
        key = _norm(w["word"])
        run_len = run_len + 1 if key == run_key else 1
        run_key = key
        if run_len <= keep:
            kept.append({**w, "word": collapse_text(w["word"], keep)})
    changed = len(kept) != len(words) or any(a["word"] != b["word"] for a, b in zip(kept, words))
    if changed:
        seg["words"] = kept
        seg["text"] = " ".join(w["word"] for w in kept)
        seg["end"] = max(seg["start"], kept[-1]["end"]) if kept else seg["start"]
    return changed


def _norm(text):
    return re.sub(r"[\s.,!?~]+", "", text)


def drop_repeats(segs, max_repeats):
    kept, removed, run_text, run_len = [], 0, None, 0
    for s in segs:
        key = _norm(s["text"])
        if key == run_text:
            run_len += 1
        else:
            run_text, run_len = key, 1
        if run_len > max_repeats:
            removed += 1
        else:
            kept.append(s)
    return kept, removed


def merge_source(chunks, results, overlap, flt):
    by_index = {r["chunk_index"]: r for r in results}
    keep = flt.get("max_inner_repeats", 4)
    merged, halluc, collapsed = [], 0, 0
    for i, c in enumerate(chunks):
        lo, hi = owned_range(chunks, i, overlap)
        for s in by_index[c["index"]]["segments"]:
            start, end = c["start"] + s["start"], c["start"] + s["end"]
            if not (lo <= (start + end) / 2 < hi):
                continue
            if is_hallucination(s, flt):
                halluc += 1
                continue
            seg = {"start": round(start, 3), "end": round(end, 3), "text": s["text"].strip(),
                   "avg_prob": s.get("avg_prob")}
            if s.get("words"):
                seg["words"] = [{**w, "start": round(c["start"] + w["start"], 3),
                                 "end": round(c["start"] + w["end"], 3)} for w in s["words"]]
            if collapse_repeats(seg, keep):
                collapsed += 1
            merged.append(seg)
    merged.sort(key=lambda x: x["start"])
    merged, repeats = drop_repeats(merged, flt["max_repeats"])
    return merged, {"hallucination": halluc, "repeat": repeats, "collapsed": collapsed}


def cloud_review(cfg, work, role, chunks, results, overlap):
    from .cloudjudge import add_overlap_spots, apply_overlap, make_judge, mark_spots, overlap_spots, review_track
    from .combine import combine_words
    from .transcribe import build_sentences, flat_words
    t = cfg["transcribe"]
    ip = t.get("second_insert_prob", 0.9)
    by_index = {r["chunk_index"]: r for r in results}
    cands = []
    for i, c in enumerate(chunks):
        cand = by_index[c["index"]].get("candidates")
        if not cand:
            cands.append(None)
            continue
        a = [{**w, "uid": (i, "a", k)} for k, w in enumerate(flat_words(cand["base"]))]
        b = [{**w, "uid": (i, "b", k)} for k, w in enumerate(flat_words(cand["second"]))]
        cands.append((a, b))
    prepared, spots = [], []
    for i, c in enumerate(chunks):
        r = by_index[c["index"]]
        if cands[i] is None:
            prepared.append((r, None, None, []))
            continue
        a, b = cands[i]
        lo, hi = owned_range(chunks, i, overlap)
        flow = mark_spots(a, b, ip)
        ov = []
        for j in (i - 1, i + 1):
            if not 0 <= j < len(chunks) or cands[j] is None:
                continue
            o = chunks[j]
            z0 = max(c["start"], o["start"]); z1 = min(c["start"] + c["duration"], o["start"] + o["duration"])
            w0, w1 = max(z0, lo), min(z1, hi)
            if w1 > w0:
                ov += overlap_spots(a, b, c["start"], [(o["start"], cands[j][0]), (o["start"], cands[j][1])], w0, w1)
        flow = add_overlap_spots(flow, ov)
        prepared.append((r, a, b, ov))
        spots.append((c["start"], flow, lo, hi))
    if not spots:
        return results, [], {"error": "두 모델 후보가 없음 (second_model 꺼짐)"}
    choice, info = review_track(cfg, spots, work / "cloud", role)
    info["overlap_spots"] = sum(len(p[3]) for p in prepared)
    if choice is None:
        return results, [], info
    new, changes = [], []
    for c, (r, a, b, ov) in zip(chunks, prepared):
        if a is None:
            new.append(r)
            continue
        log = []
        words, _ = combine_words(a, b, ip, judge=make_judge(choice, ip, log), judge_insert=True)
        words = apply_overlap(words, ov, choice, log)
        words = [{k: v for k, v in w.items() if k != "uid"} for w in words]
        new.append({**r, "segments": build_sentences(words, t["split_gap"], t["max_sentence_sec"])})
        for e in log:
            changes.append({"time": fmt_clock(c["start"] + e["start"]), "start": round(c["start"] + e["start"], 2),
                            "base": e["base"], "second": e["second"],
                            "rule": e["rule"], "cloud": e["cloud"], "kind": e.get("kind", "pick")})
    changes.sort(key=lambda e: e["start"])
    return new, changes, info


def apply_names(segs, table):
    keys = sorted(table, key=len, reverse=True)
    n = 0
    for s in segs:
        words = s.get("words") or []
        changed = False
        for w in words:
            new = w["word"]
            for k in keys:
                if k in new:
                    new = new.replace(k, table[k])
            if new != w["word"]:
                w["word"] = new
                changed = True
                n += 1
        if changed:
            s["text"] = " ".join(w["word"] for w in words)
        elif not words:
            for k in keys:
                s["text"] = s["text"].replace(k, table[k])
    return n


def to_srt(segments, with_speaker=True):
    lines = []
    for n, s in enumerate(segments, 1):
        text = f"[{s['speaker']}] {s['text']}" if with_speaker else s["text"]
        lines += [str(n), f"{fmt_srt(s['start'])} --> {fmt_srt(s['end'])}", text, ""]
    return "\n".join(lines)


def to_txt(segments):
    return "\n".join(f"[{fmt_clock(s['start'])}] {s['speaker']}: {s['text']}" for s in segments) + "\n"


def run_merge(cfg, video):
    work, out = dirs(cfg, video)
    mpath = work / "chunks.json"
    if not mpath.exists():
        raise SystemExit("조각 정보가 없어요. split부터 실행해주세요.")
    manifest = read_json(mpath)
    chunks, overlap = manifest["chunks"], manifest["overlap_seconds"]

    all_segs = []
    out.mkdir(parents=True, exist_ok=True)
    cc = cfg.get("cloud_review", {})
    cloud_report, cloud_changes, cloud_names, fixes_log, cost = {}, {}, {}, {}, 0.0
    if cc.get("enabled"):
        print(f"  클라우드 검수: {cc.get('model', 'claude-sonnet-5-5')} (두 순서 모두 같은 답만 적용)")
    tracks = manifest["tracks"]
    for role, num in tracks.items():
        results = []
        for c in chunks:
            p = work / "transcript" / role / f"chunk_{c['index']:02}.json"
            if not p.exists():
                raise SystemExit(f"TRACK {num} 조각 {c['index'] + 1} 전사가 없어요. transcribe를 먼저 끝내주세요.")
            results.append(read_json(p))
        speaker = f"TRACK {num}"
        if cc.get("enabled"):
            results, changes, info = cloud_review(cfg, work, role, chunks, results, overlap)
            cloud_report[speaker] = _cloud_summary(speaker, changes, info)
            if changes:
                cloud_changes[speaker] = changes
            if info.get("names"):
                cloud_names[speaker] = info["names"]
            cost += info.get("cost", 0.0)
        segs, stats = merge_source(chunks, results, overlap, cfg["filter"])
        if cc.get("enabled") and cc.get("fix_enabled"):
            fixes_log[speaker] = _cloud_fixes(cfg, work, role, segs)
            cost += fixes_log[speaker].pop("cost", 0.0)
        table = cfg.get("names", {}).get("replace", {})
        if table:
            n = apply_names(segs, table)
            if n:
                print(f"    이름 치환표: {n}곳")
        for s in segs:
            s["source"], s["track"], s["speaker"] = role, num, speaker
        (out / f"transcript_{role}.srt").write_text(to_srt(segs, with_speaker=False), encoding="utf-8")
        print(f"  {speaker}: 문장 {len(segs)}개 "
              f"(제외: 환각 {stats['hallucination']}개, 반복 {stats['repeat']}개 / 문장 안 반복 줄임 {stats['collapsed']}개)")
        all_segs += segs

    all_segs.sort(key=lambda x: (x["start"], x["track"]))
    doc = {
        "video": manifest["video"],
        "duration": manifest["duration"],
        "tracks": sorted(tracks.values()),
    }
    if cc.get("enabled"):
        doc["cloud_review"] = {"model": cc.get("model", "claude-sonnet-5-5"), "cost_usd": round(cost, 4),
                               "tracks": cloud_report}
        write_json(out / "cloud_changes.json", {
            "설명": "클라우드 검수가 확신도 규칙과 다르게 고른 곳. base=기본 모델, second=보조 모델, "
                    "rule/cloud = 각각 고른 쪽 (a=기본, b=보조)",
            "tracks": cloud_changes, "fixes": fixes_log})
        if cloud_names:
            write_json(out / "names.json", cloud_names)
        print(f"  클라우드 검수 비용: 약 ${cost:.3f} (바뀐 곳: cloud_changes.json"
              + (", 이름 후보: names.json)" if cloud_names else ")"))
    doc["segments"] = all_segs
    write_json(out / "transcript.json", doc)
    (out / "transcript.srt").write_text(to_srt(all_segs), encoding="utf-8")
    (out / "transcript.txt").write_text(to_txt(all_segs), encoding="utf-8")
    print(f"결과 저장: {out}")
    return all_segs


def _cloud_summary(speaker, changes, info):
    if info.get("error") and "agreed" not in info:
        print(f"  {speaker}: 클라우드 검수 건너뜀 ({info['error']}) → 확신도 규칙 결과 사용")
        return {"error": info["error"]}
    cached = f", 캐시 {info['cached']}회" if info.get("cached") else ""
    print(f"  {speaker}: 다른 곳 {info['spots']}개(조각 경계 {info.get('overlap_spots', 0)}개 포함) 중 두 순서 같은 답 {info['agreed']}개, "
          f"규칙과 달라진 곳 {len(changes)}개 (호출 {info['calls']}회{cached}, ${info['cost']:.3f})"
          + (f" / 경고: {info['error']}" if info.get("error") else ""))
    return {k: info.get(k) for k in ("spots", "agreed", "answered", "calls", "cached", "error")
            if info.get(k) is not None} | {"changed": len(changes), "cost_usd": round(info["cost"], 4)}


def _cloud_fixes(cfg, work, role, segs):
    from .cloudjudge import Claude, CloudError, api_key, apply_fixes, ask_fixes
    cc = cfg.get("cloud_review", {})
    key = api_key(cc.get("api_key_env", "ANTHROPIC_API_KEY"))
    if not key:
        return {"error": "API 키 없음"}
    client = Claude(key, cc.get("model", "claude-sonnet-5-5"))
    try:
        fixes = ask_fixes(cfg, segs, work / "cloud", role, client)
    except CloudError as e:
        print(f"    수정 목록 실패 ({e}) → 건너뜀")
        return {"error": str(e), "cost": client.cost}
    applied, rejected = apply_fixes(segs, fixes)
    print(f"    수정 목록: 적용 {len(applied)}개, 거부 {len(rejected)}개")
    return {"applied": applied, "rejected": rejected, "cost": client.cost}
