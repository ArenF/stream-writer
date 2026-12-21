import os
import time
import wave

from .common import dirs, fmt_clock, read_json, run, tool, write_json
from .media import ffprobe_info, load_selection, track_key, track_label


def plan_chunks(duration, chunk_minutes, overlap):
    step = chunk_minutes * 60
    chunks, i, start = [], 0, 0.0
    while True:
        end = min(start + step + overlap, duration)
        chunks.append({"index": i, "start": round(start, 3), "duration": round(end - start, 3)})
        if end >= duration:
            return chunks
        i += 1
        start += step


def chunk_name(i):
    return f"chunk_{i:02}.wav"


def extract_full(ffmpeg, video, tracks, duration, sr, full_dir):
    full_dir.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", video]
    tmps = {}
    for role, num in tracks.items():
        tmp = full_dir / f"{role}.tmp.wav"
        tmps[role] = tmp
        cmd += ["-map", f"0:a:{num - 1}", "-af", "aresample=async=1:first_pts=0,apad",
                "-t", f"{duration:.3f}", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", tmp]
    run(cmd)
    for role, tmp in tmps.items():
        os.replace(tmp, full_dir / f"{role}.wav")


def slice_wav(src, dst, start, duration):
    with wave.open(str(src), "rb") as r:
        sr = r.getframerate()
        a = int(round(start * sr))
        n = min(int(round(duration * sr)), r.getnframes() - a)
        r.setpos(a)
        frames = r.readframes(max(n, 0))
        params = r.getparams()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    with wave.open(str(tmp), "wb") as w:
        w.setparams(params)
        w.writeframes(frames)
    os.replace(tmp, dst)


def run_split(cfg, video, force=False):
    ffmpeg = tool(cfg, "ffmpeg")
    work, _ = dirs(cfg, video)
    sp = cfg["split"]
    selected = load_selection(cfg, video)
    if not selected:
        raise SystemExit("사용할 트랙이 아직 없어요. 먼저 probe로 트랙을 골라주세요.")
    tracks = {track_key(n): n for n in selected}

    info = ffprobe_info(cfg, video)
    count = len(info["audio_tracks"])
    for num in selected:
        if num > count:
            raise SystemExit(f"{track_label(num)}이(가) 파일에 없어요 (트랙 {count}개). probe를 다시 실행해주세요.")

    chunks = plan_chunks(info["duration"], sp["chunk_minutes"], sp["overlap_seconds"])
    manifest = {
        "video": str(video),
        "duration": info["duration"],
        "chunk_minutes": sp["chunk_minutes"],
        "overlap_seconds": sp["overlap_seconds"],
        "sample_rate": sp["sample_rate"],
        "tracks": tracks,
        "chunks": chunks,
    }

    mpath = work / "chunks.json"
    if mpath.exists() and not force:
        old = read_json(mpath)
        keys = ("duration", "chunk_minutes", "overlap_seconds", "sample_rate", "tracks")
        if any(old.get(k) != manifest[k] for k in keys):
            raise SystemExit("조각 설정이나 선택한 트랙이 이전과 달라요. 다시 만들려면 --force를 붙여주세요.")

    full_dir = work / "audio" / "full"
    if force or not all((full_dir / f"{r}.wav").exists() for r in tracks):
        print(f"트랙 추출 중 ({', '.join(track_label(n) for n in selected)}) ...", end="", flush=True)
        t0 = time.time()
        extract_full(ffmpeg, video, tracks, info["duration"], sp["sample_rate"], full_dir)
        print(f" 완료 ({time.time() - t0:.0f}초)")
    else:
        print("트랙 전체 WAV 이미 있음, 건너뜀")

    print(f"조각 {len(chunks)}개로 자르기")
    for c in chunks:
        for role in tracks:
            dst = work / "audio" / role / chunk_name(c["index"])
            if force or not dst.exists():
                slice_wav(full_dir / f"{role}.wav", dst, c["start"], c["duration"])
        print(f"  [{c['index'] + 1}/{len(chunks)}] {fmt_clock(c['start'])} ~ {fmt_clock(c['start'] + c['duration'])}")

    write_json(mpath, manifest)
    return manifest
