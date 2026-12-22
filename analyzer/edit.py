import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from .common import fmt_clock, fmt_srt, tool


def sec(t):
    s = 0.0
    for x in str(t).split(":"):
        s = s * 60 + float(x)
    return s


def load_highlights(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"하이라이트 목록이 없어요: {p}\n"
                         "대본을 보고 highlights.json을 먼저 만들어 주세요 (형식은 README 참고).")
    data = json.loads(p.read_text(encoding="utf-8"))
    data["items"] = sorted(data["items"], key=lambda x: sec(x["start"]))
    return data


def _ffmpeg(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"ffmpeg 실패:\n{r.stderr[-1500:]}")


def _chapters_file(path, chapters):
    path.write_text(";FFMETADATA1\n" + "".join(
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(s * 1000)}\nEND={int(e * 1000)}\ntitle={t}\n"
        for s, e, t in chapters), encoding="utf-8")


def run_cut(cfg, hpath, pad=2.0, only=None, out_name=None, clip_dir=None):
    hp = Path(hpath).resolve()
    data = load_highlights(hp)
    ff = tool(cfg, "ffmpeg")
    total = float(data.get("duration") or 1e9)
    items = [i for i in data["items"] if i["rank"] != "주의" and (not only or i["rank"] == only)]
    if not items:
        raise SystemExit("자를 구간이 없어요.")
    tmp = hp.parent / "_cuts"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    out = hp.parent / (out_name or ("highlights" + (f"_{only}" if only else "") + ".mp4"))
    parts, chapters, pos, t0 = [], [], 0.0, time.time()
    try:
        for n, it in enumerate(items, 1):
            s0 = max(0.0, sec(it["start"]) - pad)
            s1 = min(total, sec(it["end"]) + pad)
            part = tmp / f"{n:03}.mp4"
            print(f"  [{n}/{len(items)}] {fmt_clock(s0)}~{fmt_clock(s1)} {it['title']}", flush=True)
            _ffmpeg([ff, "-y", "-v", "error", "-ss", f"{s0:.3f}", "-i", data["video"], "-t", f"{s1 - s0:.3f}",
                     "-map", "0:v:0", "-map", "0:a", "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr",
                     "-cq", "20", "-b:v", "0", "-r", str(data.get("fps", 60)), "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-avoid_negative_ts", "make_zero", part])
            if clip_dir:
                safe = re.sub(r'[\\/:*?"<>|]', "", it.get("clip_name") or it["title"]).strip()[:80]
                keep = Path(clip_dir) / f"{safe}.mp4"
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(part, keep)
            parts.append(part)
            chapters.append((pos, pos + s1 - s0, f"[{it['rank']}] {it['title']}"))
            pos += s1 - s0
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        meta = tmp / "chapters.txt"
        _chapters_file(meta, chapters)
        _ffmpeg([ff, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", meta,
                 "-map", "0", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart", out])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"완료: {out} ({fmt_clock(pos)}, {out.stat().st_size / 1e9:.2f}GB, {time.time() - t0:.0f}초)")
    return out


def run_mark(cfg, hpath):
    hp = Path(hpath).resolve()
    data = load_highlights(hp)
    ff = tool(cfg, "ffmpeg")
    items = data["items"]
    total = float(data.get("duration") or sec(items[-1]["end"]))

    srt = []
    for n, it in enumerate(items, 1):
        srt += [str(n), f"{fmt_srt(sec(it['start']))} --> {fmt_srt(sec(it['end']))}",
                f"[{it['rank']}] {it['title']}", it.get("note", ""), ""]
    (hp.parent / "highlights_ranges.srt").write_text("\n".join(srt), encoding="utf-8")

    chap, pos = [], 0.0
    for it in items:
        a, b = max(sec(it["start"]), pos), sec(it["end"])
        if a > pos + 1:
            chap.append((pos, a, "(일반)"))
        if b > a:
            chap.append((a, b, f"★ [{it['rank']}] {it['title']}"))
            pos = b
    if total > pos + 1:
        chap.append((pos, total, "(일반)"))
    meta = hp.parent / "_chapters.txt"
    _chapters_file(meta, chap)
    out = hp.parent / f"{Path(data['video']).stem}_marked.mp4"
    t0 = time.time()
    try:
        _ffmpeg([ff, "-y", "-v", "error", "-i", data["video"], "-i", meta, "-map", "0:v", "-map", "0:a",
                 "-map_metadata", "0", "-map_chapters", "1", "-c", "copy", out])
    finally:
        meta.unlink(missing_ok=True)
    print(f"원본 복사본: {out} (챕터 {len(chap)}개, 하이라이트 {len(items)}개, {time.time() - t0:.0f}초)")
    print(f"구간 자막: {hp.parent / 'highlights_ranges.srt'}")
    return out
