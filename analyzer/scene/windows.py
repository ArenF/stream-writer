from ..common import dirs, fmt_clock, fmt_srt, write_json

WEIGHTS = {"voice_loud": 1.0, "voice_multi": 0.0, "voice_excite": 1.5,
           "game_loud": 0.3, "game_danger": 0.3, "visual": 0.3}
FEATURE_KO = {"voice_loud": "목소리 커짐", "voice_multi": "여러 명 동시에", "voice_excite": "비명/웃음/고함",
              "game_loud": "게임 소리 커짐", "game_danger": "위험 소리", "visual": "화면 변화"}


def _bins(values, step, size, n_bins, how=max):
    out = []
    for b in range(n_bins):
        a = int(b * size / step)
        e = max(a + 1, int((b + 1) * size / step))
        part = values[a:e]
        out.append(how(part) if part else 0.0)
    return out


def _median(xs):
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def rel_z(xs, half=30, cap=5.0):
    out = []
    for i, x in enumerate(xs):
        win = xs[max(0, i - half):i + half + 1]
        med = _median(win)
        mad = _median([abs(v - med) for v in win]) * 1.4826
        out.append(max(0.0, min(cap, (x - med) / max(mad, 1e-3))))
    return out


def features(sig, bin_sec=5.0):
    roles = sig["roles"]
    voices = [n for n, r in roles.items() if r == "voice" and n in sig["loudness"]]
    games = [n for n, r in roles.items() if r == "game" and n in sig["loudness"]]
    if not games:
        games = [n for n, r in roles.items() if r == "mixed" and n in sig["loudness"]]
    total = max(len(v) for v in sig["loudness"].values())
    nb = int(total // bin_sec) + 1
    f, label = {}, {}

    vz = {n: rel_z(_bins(sig["loudness"][n], 1.0, bin_sec, nb)) for n in voices}
    if vz:
        f["voice_loud"] = [max(vz[n][b] for n in vz) for b in range(nb)]
        f["voice_multi"] = [5.0 * sum(vz[n][b] > 2.0 for n in vz) / len(vz) if len(vz) > 1 else 0.0
                            for b in range(nb)]
    tags = sig.get("tags", {})
    step = 2.0
    if any(n in tags for n in voices):
        per = {}
        for n in voices:
            if n not in tags:
                continue
            rows = tags[n]
            step = rows[1]["t"] - rows[0]["t"] if len(rows) > 1 else 2.0
            per[n] = _bins([r["excite"] for r in rows], step, bin_sec, nb)
            for b in range(nb):
                a = int(b * bin_sec / step)
                best = max(rows[a:a + max(1, int(bin_sec / step))] or [{}], key=lambda r: r.get("excite", 0))
                if best.get("excite", 0) > 0.3:
                    label.setdefault(b, []).append(f"TRACK {n} {best['excite_label']}")
        f["voice_excite"] = [5.0 * max(per[n][b] for n in per) for b in range(nb)]
    if games:
        g = games[0]
        f["game_loud"] = rel_z(_bins(sig["loudness"][g], 1.0, bin_sec, nb))
        if g in tags:
            rows = tags[g]
            raw = _bins([r["danger"] for r in rows], step, bin_sec, nb)
            f["game_danger"] = rel_z(raw)
            for b in range(nb):
                a = int(b * bin_sec / step)
                best = max(rows[a:a + max(1, int(bin_sec / step))] or [{}], key=lambda r: r.get("danger", 0))
                if best.get("danger", 0) > 0.3 and f["game_danger"][b] > 1.5:
                    label.setdefault(b, []).append(f"게임 {best['danger_label']}")
    if sig.get("visual"):
        f["visual"] = rel_z(_bins(sig["visual"], 1.0, bin_sec, nb, how=lambda p: sum(p) / len(p)))
    return f, label, nb


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    for k, i in enumerate(order):
        out[i] = k / max(1, len(xs) - 1)
    return out


def score(f, nb, weights=None):
    w = {k: v for k, v in (weights or WEIGHTS).items() if k in f and v > 0}
    tot = sum(w.values()) or 1.0
    r = {k: ranks(f[k]) for k in w}
    raw = [sum(w[k] * r[k][b] for k in w) / tot for b in range(nb)]
    return [(raw[max(0, b - 1)] + 2 * raw[b] + raw[min(nb - 1, b + 1)]) / 4 for b in range(nb)]


def pick_windows(sc, bin_sec=5.0, top=40, min_len=15, max_len=120, pad=5.0):
    nb = len(sc)
    base = _median(sc)
    used = [False] * nb
    wins = []
    for b in sorted(range(nb), key=lambda i: -sc[i]):
        if len(wins) >= top or sc[b] <= base:
            break
        if used[b]:
            continue
        lo = hi = b
        cut = max(base, 0.5 * sc[b])
        while lo > 0 and not used[lo - 1] and sc[lo - 1] >= cut and (hi - lo + 1) * bin_sec < max_len:
            lo -= 1
        while hi < nb - 1 and not used[hi + 1] and sc[hi + 1] >= cut and (hi - lo + 1) * bin_sec < max_len:
            hi += 1
        start = max(0.0, lo * bin_sec - pad)
        end = (hi + 1) * bin_sec + pad
        if end - start < min_len:
            mid = (start + end) / 2
            start, end = max(0.0, mid - min_len / 2), mid + min_len / 2
        for i in range(int(start // bin_sec), min(nb, int(end // bin_sec) + 1)):
            used[i] = True
        wins.append({"start": round(start, 1), "end": round(end, 1), "peak_bin": b,
                     "score": round(sc[b], 3), "mean": round(sum(sc[lo:hi + 1]) / (hi - lo + 1), 3)})
    return wins


def describe(win, f, label, bin_sec=5.0, weights=None):
    lo, hi = int(win["start"] // bin_sec), int(win["end"] // bin_sec)
    rng = range(lo, min(hi + 1, len(next(iter(f.values())))))
    keys = [k for k in f if (weights or WEIGHTS).get(k, 0) > 0]
    strong = sorted(((max(f[k][b] for b in rng), k) for k in keys), reverse=True)
    reasons = [FEATURE_KO[k] for v, k in strong if v >= 2.0][:3]
    seen, labels = set(), []
    for b in rng:
        for l in label.get(b, []):
            if l not in seen:
                seen.add(l)
                labels.append(l)
    return reasons, labels[:5]


def run_windows(cfg, video, sig):
    sc_cfg = cfg.get("scene", {})
    bin_sec = sc_cfg.get("bin_seconds", 5.0)
    f, label, nb = features(sig, bin_sec)
    weights = {**WEIGHTS, **sc_cfg.get("weights", {})}
    sc = score(f, nb, weights)
    wins = pick_windows(sc, bin_sec, sc_cfg.get("top", 40), sc_cfg.get("min_seconds", 15),
                        sc_cfg.get("max_seconds", 120), sc_cfg.get("pad_seconds", 5.0))
    for w in wins:
        w["reasons"], w["labels"] = describe(w, f, label, bin_sec, weights)
    wins.sort(key=lambda w: w["start"])
    work, out = dirs(cfg, video)
    write_json(work / "scene" / "score.json", {"bin_seconds": bin_sec, "score": [round(x, 3) for x in sc],
                                                "features": {k: [round(x, 2) for x in v] for k, v in f.items()}})
    write_json(out / "scene_candidates.json", {"video": str(video), "bin_seconds": bin_sec,
                                               "features": list(f), "items": wins})
    txt, srt = [], []
    for n, w in enumerate(wins, 1):
        why = ", ".join(w["reasons"]) or "-"
        tag = " / ".join(w["labels"])
        txt.append(f"[{fmt_clock(w['start'])}~{fmt_clock(w['end'])}] 흥분도 {w['score']:.2f}  {why}"
                   + (f"\n    소리: {tag}" if tag else ""))
        srt += [str(n), f"{fmt_srt(w['start'])} --> {fmt_srt(w['end'])}", f"흥분도 {w['score']:.2f} {why}", tag, ""]
    (out / "scene_candidates.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    (out / "scene_candidates.srt").write_text("\n".join(srt), encoding="utf-8")
    return wins, f, sc


def export_review(cfg, video, top=20, pad=0.0, clips=None):
    import csv
    import json
    import shutil
    from ..edit import run_cut, sec as _sec
    work, out = dirs(cfg, video)
    total, fps_s = video_duration(cfg, video)
    if clips is None:
        data = json.loads((out / "scene_candidates.json").read_text(encoding="utf-8"))
        clips = clip_ranges(data["items"], total, top, cfg.get("scene", {}).get("clip_min_seconds", 120.0))
    hl = []
    hp = out / "highlights.json"
    if hp.exists():
        hl = json.loads(hp.read_text(encoding="utf-8"))["items"]
    dest = out / "scene_review"
    dest.mkdir(exist_ok=True)
    items = []
    for c in sorted(clips, key=lambda x: x["start"]):
        why = ", ".join(c["reasons"]) or "-"
        st = fmt_clock(c["start"]).replace(":", "-")
        items.append({"rank": "후보", "start": fmt_clock(c["start"]), "end": fmt_clock(c["end"]),
                      "title": f"#{c['rank_no']} 흥분도 {c['score']:.2f} {why}",
                      "clip_name": f"{c['rank_no']:02} [{st}] {why.replace(', ', '+')}"})
    a, _, b = str(fps_s).partition("/")
    meta = {"video": str(video), "duration": total, "fps": round(float(a) / float(b or 1)), "items": items}
    jp = dest / "review_list.json"
    jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(dest / "checklist.csv", "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["번호", "영상 속 위치", "원본 시작", "원본 끝", "길이(초)", "흥분도", "이유", "소리",
                     "기존 하이라이트", "판정(긴박/웃김/평범/틀림)", "메모"])
        pos = 0.0
        for c in sorted(clips, key=lambda x: x["start"]):
            over = [h["title"] for h in hl if min(_sec(h["end"]), c["end"]) - max(_sec(h["start"]), c["start"]) > 3]
            cw.writerow([c["rank_no"], fmt_clock(pos), fmt_clock(c["start"]), fmt_clock(c["end"]),
                         round(c["end"] - c["start"]), c["score"], ", ".join(c["reasons"]),
                         " / ".join(c["labels"]), " / ".join(over), "", ""])
            pos += c["end"] - c["start"]
    shutil.rmtree(dest / "clips", ignore_errors=True)
    mp4 = run_cut(cfg, jp, pad=pad, out_name="scene_review.mp4", clip_dir=dest / "clips")
    return mp4, dest / "checklist.csv"


def clip_ranges(wins, total, top=10, min_len=120.0, bin_sec=5.0):
    picked = sorted(wins, key=lambda w: -w["score"])[:top]
    clips = []
    for rank, w in enumerate(picked, 1):
        a, b = w["start"], w["end"]
        if b - a < min_len:
            peak = w.get("peak_bin", 0) * bin_sec + bin_sec / 2
            mid = peak if a <= peak <= b else (a + b) / 2
            a, b = mid - min_len / 2, mid + min_len / 2
            if a < 0:
                a, b = 0.0, min_len
            if total and b > total:
                a, b = max(0.0, total - min_len), total
        clips.append({"start": round(a, 1), "end": round(b, 1), "score": w["score"], "ranks": [rank],
                      "peaks": [w.get("peak_bin", 0) * bin_sec + bin_sec / 2],
                      "reasons": list(w.get("reasons", [])), "labels": list(w.get("labels", [])),
                      "windows": [[w["start"], w["end"]]]})
    clips.sort(key=lambda c: c["start"])
    merged = []
    for c in clips:
        if merged and c["start"] < merged[-1]["end"]:
            m = merged[-1]
            m["end"] = max(m["end"], c["end"])
            m["score"] = max(m["score"], c["score"])
            m["ranks"] += c["ranks"]
            m["peaks"] += c["peaks"]
            m["windows"] += c["windows"]
            m["reasons"] += [r for r in c["reasons"] if r not in m["reasons"]]
            m["labels"] += [l for l in c["labels"] if l not in m["labels"]]
        else:
            merged.append(c)
    for c in merged:
        c["rank_no"] = min(c["ranks"])
    return sorted(merged, key=lambda c: c["rank_no"])


def video_duration(cfg, video):
    import json
    work, _ = dirs(cfg, video)
    tp = work / "tracks.json"
    if tp.exists():
        d = json.loads(tp.read_text(encoding="utf-8"))
        return d.get("duration"), d.get("video_stream", {}).get("fps", "60/1")
    return None, "60/1"
