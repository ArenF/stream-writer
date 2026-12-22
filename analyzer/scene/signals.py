import re
import subprocess
import time
from pathlib import Path

from ..common import dirs, read_json, tool, write_json

VOICE_EXCITE = {
    "Screaming", "Shout", "Yell", "Battle cry", "Children shouting", "Bellow", "Whoop",
    "Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
    "Gasp", "Pant", "Groan", "Whimper", "Crying, sobbing", "Wail, moan", "Grunt",
}
GAME_DANGER = {
    "Roar", "Growling", "Explosion", "Gunshot, gunfire", "Machine gun", "Fusillade", "Boom",
    "Burst, pop", "Alarm", "Siren", "Civil defense siren", "Buzzer", "Smoke detector, smoke alarm",
    "Fire alarm", "Alarm clock", "Scary music", "Exciting music", "Angry music", "Thunder",
    "Smash, crash", "Breaking", "Shatter", "Thump, thud", "Slam", "Bang", "Eruption",
}


def guess_roles(info):
    sel = set(info.get("selected", []))
    roles = {}
    for t in info["audio_tracks"]:
        n = t["track"]
        if n in sel:
            roles[str(n)] = "voice"
        elif t.get("mean_db") is None or t["mean_db"] < -60:
            roles[str(n)] = "silent"
        elif t.get("speech_ratio", 0) < 0.03:
            roles[str(n)] = "game"
        else:
            roles[str(n)] = "mixed"
    return roles


def load_roles(cfg, video, game=None, mixed=None):
    work, _ = dirs(cfg, video)
    tp = work / "tracks.json"
    if not tp.exists():
        raise SystemExit("트랙 정보가 없어요. 먼저 probe를 실행해주세요.")
    info = read_json(tp)
    roles = info.get("roles") or guess_roles(info)
    for n, r in [(game, "game"), (mixed, "mixed")]:
        if n is not None:
            for k, v in list(roles.items()):
                if v == r:
                    roles[k] = "silent"
            roles[str(n)] = r
    if roles != info.get("roles"):
        info["roles"] = roles
        write_json(tp, info)
    return roles, info


def _run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return r.stdout


def track_wav(cfg, video, n):
    work, _ = dirs(cfg, video)
    full = work / "audio" / "full" / f"track{n}.wav"
    if full.exists():
        return full
    out = work / "scene" / "audio" / f"track{n}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        _run([tool(cfg, "ffmpeg"), "-v", "error", "-y", "-i", video, "-map", f"0:a:{n - 1}",
              "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out])
    return out


def loudness(cfg, wav):
    txt = _run([tool(cfg, "ffmpeg"), "-v", "error", "-i", wav, "-af",
                "asetnsamples=n=16000:p=0,astats=metadata=1:reset=1,"
                "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-", "-f", "null", "-"])
    vals = []
    for m in re.finditer(r"RMS_level=(-?[\d.]+|-inf)", txt):
        v = m.group(1)
        vals.append(-100.0 if v == "-inf" else max(-100.0, round(float(v), 1)))
    return vals


def visual(cfg, video, fps=2):
    base = [tool(cfg, "ffmpeg"), "-v", "error"]
    tail = ["-i", video, "-an", "-vf", f"fps={fps},scale=320:-2,select='gte(scene,0)',"
            "metadata=print:key=lavfi.scene_score:file=-", "-f", "null", "-"]
    hw = cfg.get("scene", {}).get("hwaccel", "cuda")
    try:
        txt = _run(base + (["-hwaccel", hw] if hw else []) + tail)
    except RuntimeError:
        txt = _run(base + tail)
    scores = [float(x) for x in re.findall(r"scene_score=([\d.]+)", txt)]
    per_sec = []
    for i in range(0, len(scores), fps):
        part = scores[i:i + fps]
        per_sec.append(round(sum(part) / len(part), 4))
    return per_sec


def ced_tags(ced, wav, loud, step=2.0, quiet_db=-55.0, top=3):
    from .audiotag import read_wav_f32
    idx_v = [i for i, l in enumerate(ced.labels) if l in VOICE_EXCITE]
    idx_g = [i for i, l in enumerate(ced.labels) if l in GAME_DANGER]
    rows = []
    total = len(loud)
    t = 0.0
    while t < total:
        a, b = int(t), min(total, int(t + step))
        if b <= a or max(loud[a:b]) < quiet_db:
            rows.append({"t": t, "excite": 0.0, "danger": 0.0, "top": []})
        else:
            pcm, sr = read_wav_f32(wav, t, step)
            p = ced.probs(pcm, sr)
            best = sorted(range(ced.n), key=lambda i: -p[i])[:top]
            rows.append({
                "t": t,
                "excite": round(max(p[i] for i in idx_v), 3),
                "excite_label": ced.labels[max(idx_v, key=lambda i: p[i])],
                "danger": round(max(p[i] for i in idx_g), 3),
                "danger_label": ced.labels[max(idx_g, key=lambda i: p[i])],
                "top": [[ced.labels[i], round(p[i], 2)] for i in best],
            })
        t += step
    return rows


def run_signals(cfg, video, roles, force=False, tags=True):
    work, _ = dirs(cfg, video)
    sp = work / "scene" / "signals.json"
    sig = read_json(sp) if sp.exists() and not force else {}
    sc = cfg.get("scene", {})
    sig["roles"] = roles
    use = {k: v for k, v in roles.items() if v in ("voice", "game", "mixed")}

    sig.setdefault("loudness", {})
    for n, role in use.items():
        if n in sig["loudness"]:
            continue
        t0 = time.time()
        sig["loudness"][n] = loudness(cfg, track_wav(cfg, video, int(n)))
        print(f"  음량 TRACK {n} ({role}): {time.time() - t0:.0f}초", flush=True)
        write_json(sp, sig)

    if "visual" not in sig:
        t0 = time.time()
        print("  화면 변화 측정 중...", end="", flush=True)
        sig["visual"] = visual(cfg, video)
        print(f" {time.time() - t0:.0f}초", flush=True)
        write_json(sp, sig)

    if tags:
        sig.setdefault("tags", {})
        has_game = "game" in use.values()
        need = [n for n, r in use.items() if n not in sig["tags"] and not (r == "mixed" and has_game)]
        if need:
            from .audiotag import Ced
            ced = Ced(sc.get("ced_dll", "tools/ced/ced.dll"), sc.get("ced_model", "models/ced-base-f16.gguf"))
            try:
                for n in need:
                    t0 = time.time()
                    print(f"  소리 분류 TRACK {n} ({use[n]})...", end="", flush=True)
                    sig["tags"][n] = ced_tags(ced, track_wav(cfg, video, int(n)), sig["loudness"][n],
                                              sc.get("tag_step", 2.0))
                    print(f" {time.time() - t0:.0f}초", flush=True)
                    write_json(sp, sig)
            finally:
                ced.close()
    write_json(sp, sig)
    return sig
