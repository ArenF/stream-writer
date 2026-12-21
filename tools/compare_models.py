import copy
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from analyzer.common import fmt_clock, load_config
from analyzer.split import slice_wav
from analyzer.transcribe import transcribe_chunk

SAMPLES = [
    ("A_게임중_리액션", 2, 1800, 720),
    ("B_4인_대화", 3, 2220, 540),
]
MODELS = [
    ("large-v3", "models/ggml-large-v3.bin", "large.v3"),
    ("large-v3-turbo", "models/ggml-large-v3-turbo.bin", "large.v3.turbo"),
    ("komixv2-medium", "models/ggml-komixv2-medium.bin", "medium"),
    ("buzzasr-large", "models/ggml-buzzasr-korean.bin", "large.v3"),
    ("buzzasr+fallback", "models/ggml-buzzasr-korean.bin", "large.v3"),
    ("buzzasr+fallback+v3", "models/ggml-buzzasr-korean.bin", "large.v3"),
]


def max_repeat(text):
    toks = text.split()
    best = run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    m = re.search(r"(.{1,3})\1{9,}", text)
    if m:
        best = max(best, len(m.group(0)) // len(m.group(1)))
    return best


def metrics(segs):
    words = [w for s in segs for w in s.get("words", [])]
    return {
        "sentences": len(segs),
        "chars": sum(len(s["text"].replace(" ", "")) for s in segs),
        "consecutive_dup": sum(1 for a, b in zip(segs, segs[1:]) if a["text"] == b["text"]),
        "repeat_sentences": sum(1 for s in segs if max_repeat(s["text"]) >= 5),
        "low_conf_words": round(sum(1 for w in words if w["prob"] < 0.5) / len(words), 3) if words else 0,
        "zero_len_words": sum(1 for w in words if w["end"] - w["start"] <= 0),
    }


def main():
    video_name, out = sys.argv[1], Path(sys.argv[2])
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    out.mkdir(parents=True, exist_ok=True)
    base = load_config()
    base["transcribe"]["max_context"] = 3
    full = ROOT / "work" / video_name / "audio" / "full"
    results = json.loads((out / "results.json").read_text("utf-8")) if (out / "results.json").exists() else {}

    for sname, track, start, dur in SAMPLES:
        wav = out / f"{sname}.wav"
        if not wav.exists():
            slice_wav(full / f"track{track}.wav", wav, start, dur)
        for mname, mfile, dtw in MODELS:
            if only and mname not in only:
                continue
            if not (ROOT / mfile).exists():
                print(f"[건너뜀] {mname}: 모델 파일 없음")
                continue
            cfg = copy.deepcopy(base)
            cfg["transcribe"]["model"], cfg["transcribe"]["dtw_preset"] = mfile, dtw
            if not mname.endswith("+fallback"):
                cfg["transcribe"]["fallback_model"] = ""
            t0 = time.time()
            if "+v3" not in mname:
                cfg["transcribe"]["second_model"] = ""
            segs, speech, _, _ = transcribe_chunk(cfg, wav, out / "tmp" / mname, out / "logs" / f"{sname}_{mname}.log")
            el = time.time() - t0
            for s in segs:
                s["start"] += start
                s["end"] += start
                for w in s.get("words", []):
                    w["start"] += start
                    w["end"] += start
            m = metrics(segs)
            m.update({"seconds": round(el, 1), "speech_seconds": round(speech, 1), "sample_seconds": dur})
            results.setdefault(sname, {})[mname] = {"metrics": m, "segments": segs}
            print(f"{sname} | {mname:<15} | {el:5.0f}초 | 문장 {m['sentences']:4} | 글자 {m['chars']:5} | "
                  f"연속중복 {m['consecutive_dup']} | 반복문장 {m['repeat_sentences']} | 저신뢰 {m['low_conf_words']*100:.1f}%",
                  flush=True)
            (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()

