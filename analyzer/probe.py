import array
import math
import os
import re
import sys
import time
import wave

from .common import dirs, fmt_clock, run, tool, write_json
from .media import ffprobe_info, track_label
from .transcribe import detect_speech, transcribe_chunk


def extract_samples(cfg, video, info, out_dir):
    pc = cfg["probe"]
    ffmpeg = tool(cfg, "ffmpeg")
    dur = info["duration"]
    sec = min(pc["sample_seconds"], dur)
    tracks = [t["track"] for t in info["audio_tracks"]]
    files = {n: [] for n in tracks}
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(pc["points"]):
        start = max(0.0, min(dur * p, dur - sec))
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.2f}", "-i", video]
        for n in tracks:
            f = out_dir / f"track{n}_{k}.wav"
            files[n].append((start, f))
            cmd += ["-map", f"0:a:{n - 1}", "-af", "aresample=async=1:first_pts=0,apad",
                    "-t", f"{sec:.2f}", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", f]
        run(cmd)
    return files


def level_db(path):
    with wave.open(str(path), "rb") as r:
        a = array.array("h", r.readframes(r.getnframes()))
    if sys.byteorder == "big":
        a.byteswap()
    if not a:
        return float("-inf"), float("-inf")
    rms = math.sqrt(sum(x * x for x in a) / len(a))
    peak = max(abs(min(a)), abs(max(a)))
    to_db = lambda v: 20 * math.log10(v / 32768) if v > 0 else float("-inf")
    return to_db(rms), to_db(peak)


def concat_wavs(paths, dst):
    with wave.open(str(dst), "wb") as w:
        for i, p in enumerate(paths):
            with wave.open(str(p), "rb") as r:
                if i == 0:
                    w.setparams(r.getparams())
                w.writeframes(r.readframes(r.getnframes()))


def recommend_exclude(tracks, min_ratio):
    return [t["track"] for t in tracks if t["speech_ratio"] < min_ratio]


def parse_track_list(text, count):
    nums = [int(x) for x in re.findall(r"\d+", text)]
    bad = [n for n in nums if not 1 <= n <= count]
    if bad:
        raise ValueError(f"없는 트랙 번호: {bad} (1~{count})")
    return sorted(set(nums))


def ask_exclude(count, default):
    shown = " ".join(map(str, default)) if default else "없음"
    if not sys.stdin.isatty():
        print(f"(입력할 수 없는 환경이라 추천대로 진행: 제외 {shown})")
        return default
    while True:
        text = input(f"\n제외할 트랙 번호를 입력하세요 (예: 1 5). 엔터만 누르면 추천대로 [{shown}]: ").strip()
        if not text:
            return default
        if text in ("0", "없음", "none"):
            return []
        try:
            return parse_track_list(text, count)
        except ValueError as e:
            print(f"  {e}. 다시 입력해주세요.")


def run_probe(cfg, video, exclude=None, preview=None):
    pc = cfg["probe"]
    preview = pc["preview"] if preview is None else preview
    info = ffprobe_info(cfg, video)
    work, _ = dirs(cfg, video)
    count = len(info["audio_tracks"])

    print(f"영상: {video}")
    print(f"길이: {fmt_clock(info['duration'])}")
    if info["video_stream"]:
        vs = info["video_stream"]
        print(f"화면: {vs['codec']} {vs['width']}x{vs['height']} ({vs['fps']} fps)")
    print(f"오디오 트랙: {count}개")
    if count == 0:
        raise SystemExit("오디오 트랙이 없어요.")

    if exclude is not None:
        bad = [n for n in exclude if not 1 <= n <= count]
        if bad:
            raise SystemExit(f"없는 트랙 번호: {bad} (1~{count})")

    t0 = time.time()
    sdir = work / "probe"
    points = ", ".join(fmt_clock(info["duration"] * p) for p in pc["points"])
    print(f"\n샘플 지점: {points} (각 {pc['sample_seconds']}초)")
    print("트랙 해석 중 ...", flush=True)
    files = extract_samples(cfg, video, info, sdir)

    for t in info["audio_tracks"]:
        n = t["track"]
        print(f"  {track_label(n)} ...", end="", flush=True)
        levels = [level_db(f) for _, f in files[n]]
        t["mean_db"] = round(max(m for m, _ in levels), 1)
        t["peak_db"] = round(max(p for _, p in levels), 1)
        joined = sdir / f"track{n}_all.wav"
        concat_wavs([f for _, f in files[n]], joined)
        total = sum(pc["sample_seconds"] for _ in files[n])
        speech = sum(b - a for a, b in detect_speech(cfg, joined))
        t["speech_ratio"] = round(min(speech / total, 1.0), 3) if total else 0.0
        t["preview"] = ""
        if preview and speech >= 2:
            segs, _, _, _ = transcribe_chunk(cfg, joined, sdir / f"tmp{n}", sdir / f"track{n}.log")
            t["preview"] = " / ".join(s["text"] for s in segs)
        print(" 완료")

    for f in sdir.glob("*.wav"):
        os.remove(f)

    rec = recommend_exclude(info["audio_tracks"], pc["min_speech_ratio"])
    print(f"\n트랙     | 이름                 | 평균 dB | 최대 dB | 말소리  | 미리보기")
    for t in info["audio_tracks"]:
        mean = "무음" if t["mean_db"] == float("-inf") else f"{t['mean_db']:6.1f}"
        peak = "무음" if t["peak_db"] == float("-inf") else f"{t['peak_db']:6.1f}"
        mark = "  <- 제외 추천 (말소리 거의 없음)" if t["track"] in rec else ""
        pv = t["preview"][:60] + ("..." if len(t["preview"]) > 60 else "")
        print(f"{track_label(t['track']):<8} | {t['title'][:20]:<20} | {mean:>7} | {peak:>7} | "
              f"{t['speech_ratio'] * 100:5.1f}% | {pv}{mark}")
    print(f"(해석 {time.time() - t0:.0f}초)")

    if exclude is None:
        exclude = ask_exclude(count, rec)
    selected = [t["track"] for t in info["audio_tracks"] if t["track"] not in exclude]
    if not selected:
        raise SystemExit("모든 트랙을 제외하면 전사할 게 없어요.")

    print(f"\n사용할 트랙: {', '.join(track_label(n) for n in selected)}")
    print(f"제외할 트랙: {', '.join(track_label(n) for n in exclude) or '없음'}")

    for t in info["audio_tracks"]:
        for k in ("mean_db", "peak_db"):
            if t[k] == float("-inf"):
                t[k] = None
    write_json(work / "tracks.json", {**info, "selected": selected, "excluded": sorted(exclude)})
    return selected
