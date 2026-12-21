import difflib
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

from .combine import _avg, norm
from .common import fmt_clock, read_json, write_json

API_URL = "https://api.anthropic.com/v1/messages"
PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}

CONTEXT = "게임 방송 녹화의 음성. 디스코드로 여러 명이 대화."

PICK_SYSTEM = (
    "너는 한국어 방송 자막 검수자야. 음성 인식 모델 두 개로 받아쓴 대본을 받아. "
    "[번호: A=… / B=…] 로 표시된 곳은 두 모델이 다르게 들은 부분이야. "
    "대본 전체의 대화 흐름, 반복해서 나오는 이름, 게임 상황을 보고 실제로 말했을 쪽을 골라. "
    "방송 구어체, 욕설, 줄임말, 감탄사, 반복은 실제로 한 말일 수 있으니 표준어가 아니라는 이유로 고르지 마. "
    '출력은 JSON 하나만: {"1":"A","2":"B",...} 모든 번호 포함.')

NAMES_SYSTEM = (
    "너는 한국어 방송 대본 분석가야. 음성 인식으로 받아쓴 대본(오타 많음)을 읽고, 대본에 반복해서 나오는 "
    "참가자 이름/닉네임, 게임 이름, 게임 안의 고유 용어를 정리해. 같은 이름이 다르게 받아써진 변형도 함께 적어. "
    "[번호: A=… / B=…] 는 두 모델이 다르게 들은 곳이니 양쪽을 다 참고해. "
    '출력은 JSON 하나만: {"참가자": [{"이름": "...", "변형": ["..."]}], "게임": "...", '
    '"용어": [{"표기": "...", "변형": ["..."]}]}')

FIX_SYSTEM = (
    "너는 한국어 방송 자막 검수자야. 음성 인식으로 받아쓴 게임 방송 대본을 받아. 각 줄 앞에 줄 번호가 있어.\n"
    "대본 전체의 흐름과 상황을 보고, 음성 인식이 발음이 비슷한 다른 말로 잘못 적은 곳을 고쳐.\n"
    "고칠 것: (1) 문맥상 말이 안 되는데 발음이 비슷한 단어가 따로 있는 곳 (예: 문맥상 '레벨'인데 '내벨', "
    "'아이템'인데 '아이탬', '상점'인데 '성점'), "
    "(2) 대본에 반복해서 나오는 참가자 이름/게임 용어가 비슷한 글자로 잘못 적힌 곳.\n"
    "고치지 말 것: 방송 구어체, 욕설, 비속어, 줄임말, 사투리, 감탄사, 웃음, 반복, 비문, 맞춤법이나 띄어쓰기만 틀린 곳. "
    "표준어로 다듬지 말고 말투도 바꾸지 마. 빠진 말을 지어내지 마. 확실하지 않으면 고치지 마.\n"
    "from은 그 줄에 실제로 있는 글자 그대로(한두 단어), to는 고친 글자.\n"
    '출력은 JSON 하나만: {"fixes": [{"line": 줄번호, "from": "원래 글자", "to": "고친 글자"}]}')

_PUNCT = re.compile(r"[.,!?~'\"‘’“”]+")


def strip_punct(text):
    return _PUNCT.sub("", text).strip()


def api_key(env_name="ANTHROPIC_API_KEY"):
    key = os.environ.get(env_name)
    if key:
        return key
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, env_name)[0] or None
    except Exception:
        return None


class CloudError(Exception):
    pass


class Claude:
    def __init__(self, key, model, retries=4, timeout=600):
        self.key, self.model, self.retries, self.timeout = key, model, retries, timeout
        self.cost = 0.0
        self.tokens = [0, 0]

    def ask(self, system, user, max_tokens):
        body = json.dumps({"model": self.model, "max_tokens": max_tokens, "system": system,
                           "messages": [{"role": "user", "content": user}]}).encode()
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(API_URL, body, headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    res = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and attempt < self.retries:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise CloudError(f"HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < self.retries:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise CloudError(f"연결 실패: {e.__class__.__name__}") from None
        u = res.get("usage", {})
        self.tokens[0] += u.get("input_tokens", 0)
        self.tokens[1] += u.get("output_tokens", 0)
        pi, po = PRICE.get(self.model, (0, 0))
        self.cost += u.get("input_tokens", 0) / 1e6 * pi + u.get("output_tokens", 0) / 1e6 * po
        return "".join(c.get("text", "") for c in res.get("content", []))


def parse_picks(text):
    return {int(n): v.upper() for n, v in re.findall(r'"(\d+)"\s*:\s*"([ABab])"', text)}


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def mark_spots(base, second, insert_prob=0.9):
    sm = difflib.SequenceMatcher(None, [norm(w["word"]) for w in base],
                                 [norm(w["word"]) for w in second], autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        a, b = base[i1:i2], second[j1:j2]
        if op == "equal":
            out += a
            continue
        ta = strip_punct(" ".join(w["word"] for w in a))
        tb = strip_punct(" ".join(w["word"] for w in b))
        if a and b:
            if norm(ta) == norm(tb):
                out += a
                continue
            out.append({"start": a[0]["start"], "end": a[-1]["end"], "word": f"[{ta}/{tb}]",
                        "prob": _avg(a), "alt": (ta, tb), "key": id(a[0])})
        elif a:
            out += a
        elif _avg(b) >= insert_prob:
            out.append({"start": b[0]["start"], "end": b[-1]["end"], "word": f"[/{tb}]",
                        "prob": _avg(b), "alt": ("", tb), "key": id(b[0])})
    return out


def overlap_spots(own_a, own_b, own_cs, others, w0, w1, edge=1.0):
    sm = difflib.SequenceMatcher(None, [norm(w["word"]) for w in own_a],
                                 [norm(w["word"]) for w in own_b], autojunk=False)
    fixed = {i for op, i1, i2, _, _ in sm.get_opcodes() if op == "equal" for i in range(i1, i2)}
    win = [i for i, w in enumerate(own_a) if w0 <= own_cs + w["start"] < w1]
    if not win:
        return []
    mine = [own_a[i] for i in win]
    used, spots = set(), []
    for oth_cs, cand in others:
        theirs = [{**w, "start": w["start"] + oth_cs - own_cs, "end": w["end"] + oth_cs - own_cs}
                  for w in cand if w0 - edge <= oth_cs + w["start"] < w1 + edge]
        if not theirs:
            continue
        m = difflib.SequenceMatcher(None, [norm(w["word"]) for w in mine],
                                    [norm(w["word"]) for w in theirs], autojunk=False)
        for op, i1, i2, j1, j2 in m.get_opcodes():
            if op != "replace" or i1 == 0 or j1 == 0 or i2 == len(mine) or j2 == len(theirs):
                continue
            idx = win[i1:i2]
            if any(i not in fixed or i in used for i in idx):
                continue
            ta = strip_punct(" ".join(w["word"] for w in mine[i1:i2]))
            tb = strip_punct(" ".join(w["word"] for w in theirs[j1:j2]))
            if norm(ta) == norm(tb) or norm(ta) == norm(strip_punct(tb)) or not ta or not tb:
                continue
            used.update(idx)
            spots.append({"run": [own_a[i] for i in idx], "alt_words": theirs[j1:j2], "text": (ta, tb)})
    return spots


def add_overlap_spots(flow, spots):
    pos = {id(w): k for k, w in enumerate(flow)}
    repl = {}
    for sp in spots:
        ks = [pos.get(id(w)) for w in sp["run"]]
        if None in ks or ks != list(range(ks[0], ks[0] + len(ks))):
            continue
        run = sp["run"]
        repl[ks[0]] = (len(ks), {"start": run[0]["start"], "end": run[-1]["end"], "word": "[경계]",
                                  "prob": _avg(run), "alt": sp["text"], "key": ("ov", id(run[0]))})
    out, k = [], 0
    while k < len(flow):
        if k in repl:
            n, item = repl[k]
            out.append(item)
            k += n
        else:
            out.append(flow[k])
            k += 1
    return out


def apply_overlap(words, spots, choice, log):
    for sp in spots:
        if choice.get(("ov", id(sp["run"][0]))) != "b":
            continue
        uids = [w["uid"] for w in sp["run"]]
        k = next((i for i, w in enumerate(words) if w.get("uid") == uids[0]), None)
        if k is None or [w.get("uid") for w in words[k:k + len(uids)]] != uids:
            continue
        new = [{**w, "src": "overlap"} for w in sp["alt_words"]]
        words[k:k + len(uids)] = new
        log.append({"start": sp["run"][0]["start"], "base": sp["text"][0], "second": sp["text"][1],
                    "rule": "a", "cloud": "b", "kind": "overlap"})
    last = 0.0
    for w in words:
        w["start"] = max(w["start"], last)
        w["end"] = max(w["end"], w["start"])
        last = w["start"]
    return words


def render(sents, swap):
    lines = []
    for s in sents:
        parts = []
        for w in s["words"]:
            if "alt" in w:
                x, y = w["alt"]
                if swap:
                    x, y = y, x
                parts.append(f"[{w['id']}: A={x or '(없음)'} / B={y or '(없음)'}]")
            else:
                parts.append(w["word"])
        lines.append(" ".join(parts))
    return "\n".join(lines)


def agreed(picks1, picks2, n):
    out = {}
    for i in range(1, n + 1):
        p, q = picks1.get(i), picks2.get(i)
        if p is None or q is None:
            continue
        first = "a" if p == "A" else "b"
        second = "b" if q == "A" else "a"
        if first == second:
            out[i] = first
    return out


def _cached(cache_dir, tag, model, system, user, max_tokens, client):
    h = hashlib.sha256(f"{model}\n{system}\n{user}\n{max_tokens}".encode()).hexdigest()[:16]
    p = cache_dir / f"{tag}_{h}.json"
    if p.exists():
        return read_json(p)["text"], True
    text = client.ask(system, user, max_tokens)
    write_json(p, {"model": model, "tag": tag, "text": text})
    return text, False


def review_track(cfg, spots_by_chunk, cache_dir, label):
    from .transcribe import build_sentences
    cc = cfg.get("cloud_review", {})
    t = cfg["transcribe"]
    model = cc.get("model", "claude-sonnet-5-5")
    info = {"model": model, "cost": 0.0, "cached": 0, "calls": 0}

    key = api_key(cc.get("api_key_env", "ANTHROPIC_API_KEY"))
    if not key:
        info["error"] = f"API 키 없음 (환경변수 {cc.get('api_key_env', 'ANTHROPIC_API_KEY')})"
        return None, info
    client = Claude(key, model)

    flow = []
    for offset, items, lo, hi in spots_by_chunk:
        for w in items:
            st = offset + w["start"]
            if lo <= st < hi:
                flow.append({**w, "start": st, "end": offset + w["end"]})
    flow.sort(key=lambda w: w["start"])
    sents = build_sentences(flow, t["split_gap"], t["max_sentence_sec"])
    alts = [w for s in sents for w in s["words"] if "alt" in w]
    for i, w in enumerate(alts, 1):
        w["id"] = i
    info["spots"] = len(alts)
    info["lines"] = len(sents)
    if not alts:
        return {}, info

    context = cc.get("context") or CONTEXT
    picks = []
    try:
        for swap in (False, True):
            user = (f"[상황]\n{context}\n\n[대본]\n{render(sents, swap)}\n\n"
                    f"번호 1부터 {len(alts)}까지 모두 고르세요.")
            text, hit = _cached(cache_dir, f"{label}_pick{'_swap' if swap else ''}", model,
                                PICK_SYSTEM, user, cc.get("max_tokens", 16000), client)
            info["cached" if hit else "calls"] += 1
            picks.append(parse_picks(text))
        if cc.get("save_names", True):
            text, hit = _cached(cache_dir, f"{label}_names", model, NAMES_SYSTEM,
                                "[대본]\n" + render(sents, False), 4000, client)
            info["cached" if hit else "calls"] += 1
            info["names"] = parse_json(text)
    except CloudError as e:
        info["error"] = str(e)
        info["cost"] = client.cost
        if len(picks) < 2:
            return None, info

    info["cost"] = client.cost
    info["answered"] = [len(p) for p in picks]
    by_id = agreed(picks[0], picks[1], len(alts))
    info["agreed"] = len(by_id)
    choice = {w["key"]: by_id[w["id"]] for w in alts if w["id"] in by_id}
    info["spot_list"] = [{"time": round(w["start"], 2), "base": w["alt"][0], "second": w["alt"][1],
                          "pick": by_id.get(w["id"]), "key": w["key"]} for w in alts]
    return choice, info


def make_judge(choice, insert_prob, log):
    def judge(out, a, b, nxt):
        first = a[0] if a else b[0]
        pick = choice.get(id(first))
        if pick is None:
            return None
        rule = ("a" if _avg(a) >= _avg(b) else "b") if a else ("b" if _avg(b) >= insert_prob else "a")
        if pick != rule:
            log.append({"start": first["start"],
                        "base": " ".join(w["word"] for w in a),
                        "second": " ".join(w["word"] for w in b),
                        "rule": rule, "cloud": pick})
        return pick
    return judge


def ask_fixes(cfg, segs, cache_dir, label, client, runs=2):
    cc = cfg.get("cloud_review", {})
    user = (f"[상황]\n{cc.get('context') or CONTEXT}\n\n[대본]\n"
            + "\n".join(f"{i}| {s['text']}" for i, s in enumerate(segs)))
    sets = []
    for r in range(runs):
        tag = f"{label}_fixes" + (f"{r + 1}" if r else "")
        text, _ = _cached(cache_dir, tag, client.model, FIX_SYSTEM, user + "\u200b" * r, 8000, client)
        j = parse_json(text) or {}
        fx = j.get("fixes", []) if isinstance(j, dict) else []
        sets.append({_fix_key(f): f for f in fx if isinstance(f, dict) and _fix_key(f)})
    keep = set(sets[0]).intersection(*sets[1:]) if sets else set()
    return [f for k, f in sets[0].items() if k in keep]


def _fix_key(f):
    try:
        return (int(f["line"]), norm(strip_punct(str(f["from"]))), norm(strip_punct(str(f["to"]))))
    except (KeyError, ValueError, TypeError):
        return None


def apply_fixes(segs, fixes, max_len=20):
    applied, rejected = [], []
    for f in fixes:
        try:
            i, fr, to = int(f["line"]), str(f["from"]).strip(), str(f["to"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if not (0 <= i < len(segs)) or not fr or len(fr) > max_len or norm(fr) == norm(to):
            rejected.append(f)
            continue
        s = segs[i]
        words = s.get("words") or []
        target = norm(fr)
        hit = None
        for a in range(len(words)):
            acc = ""
            for b in range(a, len(words)):
                acc += norm(words[b]["word"])
                if acc == target:
                    hit = (a, b)
                    break
                if not target.startswith(acc):
                    break
            if hit:
                break
        if not hit:
            k = next((k for k, w in enumerate(words) if fr in w["word"]), None)
            if k is None:
                rejected.append(f)
                continue
            words[k] = {**words[k], "word": words[k]["word"].replace(fr, to, 1), "src": "cloud_fix"}
            s["text"] = " ".join(w["word"] for w in words)
            applied.append({"time": fmt_clock(s["start"]), "from": fr, "to": to})
            continue
        a, b = hit
        toks = to.split() or [""]
        t0, t1 = words[a]["start"], words[b]["end"]
        step = (t1 - t0) / len(toks)
        new = [{"start": round(t0 + step * k, 3), "end": round(t0 + step * (k + 1), 3), "word": x,
                "prob": words[a].get("prob", 1.0), "src": "cloud_fix"} for k, x in enumerate(toks) if x]
        s["words"] = words[:a] + new + words[b + 1:]
        s["text"] = " ".join(w["word"] for w in s["words"])
        applied.append({"time": fmt_clock(s["start"]), "from": fr, "to": to})
    return applied, rejected
