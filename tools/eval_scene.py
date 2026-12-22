import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analyzer.common import dirs, load_config, read_json
from analyzer.scene.windows import WEIGHTS, features, pick_windows, score


def sec(t):
    s = 0.0
    for x in str(t).split(":"):
        s = s * 60 + float(x)
    return s


def hits(wins, items, min_overlap=5.0):
    got = []
    for it in items:
        a, b = sec(it["start"]), sec(it["end"])
        got.append(any(min(b, w["end"]) - max(a, w["start"]) >= min(min_overlap, (b - a) / 2) for w in wins))
    return got


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    video = sys.argv[1]
    tops = [int(x) for x in sys.argv[2:]] or [20, 40]
    cfg = load_config()
    work, out = dirs(cfg, video)
    sig = read_json(work / "scene" / "signals.json")
    items = [i for i in read_json(out / "highlights.json")["items"]]
    f, label, nb = features(sig)
    total = nb * 5.0
    sets = {"전체": dict(WEIGHTS)}
    for k in f:
        sets[f"{k}만"] = {x: (1.0 if x == k else 0.0) for x in WEIGHTS}
    print(f"하이라이트 {len(items)}개, 영상 {total / 60:.0f}분, 신호: {', '.join(f)}")
    for top in tops:
        print(f"\n== 후보 {top}개")
        rnd = []
        for seed in range(200):
            random.seed(seed)
            ws = []
            for _ in range(top):
                a = random.uniform(0, total - 40)
                ws.append({"start": a, "end": a + 40})
            rnd.append(sum(hits(ws, items)))
        print(f"  {'무작위(같은 개수, 40초)':<22} 평균 {sum(rnd) / len(rnd):.1f}/{len(items)}")
        for name, w in sets.items():
            wins = pick_windows(score(f, nb, w), top=top)
            h = hits(wins, items)
            cover = sum(x["end"] - x["start"] for x in wins) / total
            print(f"  {name:<22} {sum(h):>2}/{len(items)}  (영상의 {cover:.0%} 차지)")
            if name == "전체":
                miss = [i["title"] for i, x in zip(items, h) if not x]
                print("    놓친 것:", " / ".join(miss))


if __name__ == "__main__":
    main()
