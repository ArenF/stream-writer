import difflib
import re

_PUNCT = re.compile(r"[\s.,!?~]+")


def norm(word):
    return _PUNCT.sub("", word)


def _avg(ws):
    return sum(w["prob"] for w in ws) / len(ws)


def _grams(keys, n=3):
    return {tuple(keys[i:i + n]) for i in range(len(keys) - n + 1)}


def _repeats_recent(ws, out, recent):
    keys = [norm(w["word"]) for w in ws]
    if len(keys) < 4:
        return False
    g = _grams(keys)
    inner = len(g) < len(keys) - 2
    prev = _grams([norm(w["word"]) for w in out[-recent * 2:]])
    return inner or bool(g & prev)


def combine_words(base, second, insert_prob=0.9, recent=8, judge=None, judge_insert=False):
    sm = difflib.SequenceMatcher(None, [norm(w["word"]) for w in base],
                                 [norm(w["word"]) for w in second], autojunk=False)
    out = []
    stats = {"same_words": 0, "diff_spots": 0, "picked_base": 0, "picked_second": 0, "inserted_second": 0}

    def add(ws, src):
        out.extend({**w, "src": src} for w in ws)

    ops = sm.get_opcodes()
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        a, b = base[i1:i2], second[j1:j2]
        nxt = base[i2:ops[k + 1][2]][:8] if k + 1 < len(ops) and ops[k + 1][0] == "equal" else []
        if op == "equal":
            add(a, "both")
            stats["same_words"] += len(a)
            continue
        stats["diff_spots"] += 1
        if a and b:
            pick_a = _avg(a) >= _avg(b)
            if judge is not None:
                j = judge(out, a, b, nxt)
                if j is not None:
                    stats["judged"] = stats.get("judged", 0) + 1
                    if (j == "a") != pick_a:
                        stats["judge_flipped"] = stats.get("judge_flipped", 0) + 1
                    pick_a = j == "a"
            if pick_a or _repeats_recent(b, out, recent):
                add(a, "base"); stats["picked_base"] += 1
            else:
                lo, hi = b[0]["start"] - 0.3, b[-1]["end"] + 0.3
                kept = [w for w in a if not lo <= (w["start"] + w["end"]) / 2 <= hi]
                if kept:
                    stats["kept_base_outside"] = stats.get("kept_base_outside", 0) + len(kept)
                mixed = [{**w, "src": "base"} for w in kept] + [{**w, "src": "second"} for w in b]
                out.extend(sorted(mixed, key=lambda w: w["start"]))
                stats["picked_second"] += 1
        elif a:
            add(a, "base"); stats["picked_base"] += 1
        elif judge_insert and judge is not None and (j := judge(out, a, b, nxt)) is not None:
            stats["judged"] = stats.get("judged", 0) + 1
            if j == "b":
                add(b, "second"); stats["inserted_second"] += 1
        elif _avg(b) >= insert_prob:
            key = "".join(norm(w["word"]) for w in b)
            if key not in "".join(norm(w["word"]) for w in out[-recent:]):
                add(b, "second"); stats["inserted_second"] += 1

    last = 0.0
    for w in out:
        w["start"] = max(w["start"], last)
        w["end"] = max(w["end"], w["start"])
        last = w["start"]
    return out, stats
