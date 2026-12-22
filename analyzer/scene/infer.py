import base64
import hashlib
import json
import subprocess

from ..cloudjudge import Claude, CloudError, api_key
from ..common import dirs, fmt_clock, fmt_srt, read_json, tool, write_json
from .windows import _bins, clip_ranges, rel_z, video_duration

TYPES = ["추격", "전투", "공포·깜짝", "성공", "실패·사망", "웃긴 대화", "혼란", "게임 밖 화면", "평범"]

SYSTEM = (
    "너는 게임 방송 편집자야. 방송 녹화에서 잘라낸 클립 하나에 대해 화면 캡처, 자동 소리 분류 기록, 목소리 크기 변화, "
    "음성 인식 대본을 받아. 이걸 종합해서 그 클립에서 무슨 상황이 벌어졌는지 판단해. 클립 전체 흐름(시작, 사건, 결과)을 봐.\n"
    "규칙:\n"
    "- 화면, 소리, 대본 중 근거가 있는 것만 써. 근거 없는 사건을 지어내지 마.\n"
    "- 소리 분류 기록은 자동이라 자주 틀려. 화면이나 대본과 맞지 않으면 무시해.\n"
    "- 대본도 음성 인식이라 틀린 글자가 있을 수 있어.\n"
    "- 사람은 'TRACK n'으로만 불러. 이름을 지어내지 마. 게임 캐릭터나 대상은 화면에 보이는 대로 불러.\n"
    "- 화면이 게임이 아니면(웹페이지, 설문지, 바탕화면 등) game_screen=false, type='게임 밖 화면'.\n"
    "- 말이 거의 없어도 화면과 소리로 긴박한 상황이면 그 상황으로 판단해.\n"
    "- 결과는 반드시 report_scene 도구를 한 번 호출해서 보고해. 다른 설명은 쓰지 마. 문장은 한국어로 짧고 구체적으로."
)

TOOL = {
    "name": "report_scene",
    "description": "구간의 상황 판단 결과를 보고한다.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "클립 제목 (15자 이내)"},
            "situation": {"type": "string", "description": "무슨 일이 벌어졌는지 1~2문장"},
            "type": {"type": "string", "enum": TYPES},
            "intensity": {"type": "number", "description": "긴박하거나 재미있는 정도 0~1"},
            "game_screen": {"type": "boolean"},
            "evidence": {"type": "array", "items": {"type": "string"}, "description": "판단 근거 2~4개"},
            "confidence": {"type": "string", "enum": ["높음", "보통", "낮음"]},
            "highlight": {"type": "boolean", "description": "하이라이트로 쓸 만한가"},
        },
        "required": ["title", "situation", "type", "intensity", "game_screen", "evidence", "confidence", "highlight"],
    },
}


def ask_tool(client, system, content, max_tokens=1500):
    import time
    import urllib.error
    import urllib.request
    from ..cloudjudge import API_URL, PRICE
    body = json.dumps({"model": client.model, "max_tokens": max_tokens, "system": system,
                       "tools": [TOOL], "tool_choice": {"type": "auto"},
                       "messages": [{"role": "user", "content": content}]}).encode()
    headers = {"x-api-key": client.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for attempt in range(client.retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(API_URL, body, headers), timeout=client.timeout) as r:
                res = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < client.retries:
                time.sleep(10 * (attempt + 1))
                continue
            detail = e.read().decode(errors="replace")[:300]
            raise CloudError(f"HTTP {e.code} {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < client.retries:
                time.sleep(10 * (attempt + 1))
                continue
            raise CloudError(f"연결 실패: {e.__class__.__name__}") from None
    u = res.get("usage", {})
    pi, po = PRICE.get(client.model, (0, 0))
    cost = u.get("input_tokens", 0) / 1e6 * pi + u.get("output_tokens", 0) / 1e6 * po
    client.cost += cost
    for c in res.get("content", []):
        if c.get("type") == "tool_use" and c.get("name") == TOOL["name"]:
            return c["input"], cost
    from ..cloudjudge import parse_json
    data = parse_json("".join(c.get("text", "") for c in res.get("content", [])))
    if data and "situation" in data:
        return data, cost
    raise CloudError("도구 응답이 없어요")


def frame_times(clip, every=15.0, lo=8, hi=12):
    a, b = clip["start"], clip["end"]
    n = max(lo, min(hi, round((b - a) / every)))
    ts = [a + (b - a) * (i + 0.5) / n for i in range(n)]
    for peak in clip.get("peaks", []):
        if a <= peak <= b:
            k = min(range(n), key=lambda i: abs(ts[i] - peak))
            ts[k] = peak
    return sorted(set(round(t, 1) for t in ts))


def grab_frames(cfg, video, times, dest, width=768):
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for t in times:
        p = dest / f"{t:09.1f}.jpg"
        if not p.exists():
            subprocess.run([str(tool(cfg, "ffmpeg")), "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                            "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "5", str(p)],
                           capture_output=True)
        if p.exists():
            out.append((t, p))
    return out


def sound_log(sig, win, min_score=0.3, limit=24):
    names = {"voice": "TRACK {n}", "game": "게임", "mixed": "전체 소리"}
    lines = []
    for n, rows in sig.get("tags", {}).items():
        who = names.get(sig["roles"].get(n), "TRACK {n}").format(n=n)
        for r in rows:
            if win["start"] <= r["t"] < win["end"] and r.get("top"):
                labs = [f"{l} {p:.2f}" for l, p in r["top"] if p >= min_score and l not in ("Speech", "Silence")]
                if labs:
                    lines.append((r["t"], f"  {fmt_clock(r['t'])}  {who}: {', '.join(labs)}"))
    lines.sort()
    if len(lines) > limit:
        step = len(lines) / limit
        lines = [lines[int(i * step)] for i in range(limit)]
    return [x for _, x in lines]


def voice_state(sig, win, bin_sec=5.0):
    out = []
    for n, r in sig["roles"].items():
        if r != "voice" or n not in sig["loudness"]:
            continue
        loud = sig["loudness"][n]
        nb = int(len(loud) // bin_sec) + 1
        z = rel_z(_bins(loud, 1.0, bin_sec, nb))
        hot = [b for b in range(int(win["start"] // bin_sec), min(nb, int(win["end"] // bin_sec) + 1)) if z[b] > 2]
        if hot:
            out.append(f"  TRACK {n}: 평소보다 크게 {fmt_clock(hot[0] * bin_sec)}~{fmt_clock((hot[-1] + 1) * bin_sec)} "
                       f"({len(hot) * int(bin_sec)}초)")
    return out


def transcript_part(segs, win, ctx=10.0, limit=90):
    a, b = win["start"] - ctx, win["end"] + ctx
    lines = []
    for s in segs:
        if a <= s["start"] < b:
            mark = "" if win["start"] <= s["start"] < win["end"] else " (클립 밖)"
            lines.append(f"  [{fmt_clock(s['start'])}] {s.get('speaker', '?')}: {s['text']}{mark}")
    return lines[:limit]


def build_content(win, frames, sounds, voices, lines, context):
    head = [f"[클립] {fmt_clock(win['start'])} ~ {fmt_clock(win['end'])} ({int(win['end'] - win['start'])}초)"]
    if win.get("peaks"):
        head.append("[가장 튄 시점] " + ", ".join(fmt_clock(t) for t in sorted(win["peaks"])))
    if context:
        head.append(f"[게임/상황 정보] {context}")
    head.append(f"[자동 감지 이유] {', '.join(win.get('reasons', [])) or '-'}")
    head += ["", "[소리 기록] (자동 분류, 틀릴 수 있음)"] + (sounds or ["  (특이한 소리 없음)"])
    head += ["", "[목소리 크기]"] + (voices or ["  (평소와 비슷)"])
    head += ["", "[대본] (음성 인식, 앞뒤 10초 포함)"] + (lines or ["  (말 없음)"])
    head += ["", "[화면] 아래 캡처 순서: " + ", ".join(fmt_clock(t) for t, _ in frames)]
    content = [{"type": "text", "text": "\n".join(head)}]
    for t, p in frames:
        content.append({"type": "text", "text": f"캡처 {fmt_clock(t)}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(p.read_bytes()).decode()}})
    return content


def run_infer(cfg, video, top=10, context=None):
    sc = cfg.get("scene", {})
    cc = cfg.get("cloud_review", {})
    work, out = dirs(cfg, video)
    cand = read_json(out / "scene_candidates.json")
    sig = read_json(work / "scene" / "signals.json")
    segs = read_json(out / "transcript.json")["segments"] if (out / "transcript.json").exists() else []
    context = context if context is not None else sc.get("context", "")
    key = api_key(cc.get("api_key_env", "ANTHROPIC_API_KEY"))
    if not key:
        raise SystemExit("API 키가 없어요 (ANTHROPIC_API_KEY).")
    model = sc.get("infer_model") or cc.get("model", "claude-sonnet-5-5")
    client = Claude(key, model)
    cache = work / "scene" / "cloud"
    cache.mkdir(parents=True, exist_ok=True)
    total, _ = video_duration(cfg, video)
    wins = clip_ranges(cand["items"], total, top, sc.get("clip_min_seconds", 120.0))
    print(f"후보 상위 {top}개 → 클립 {len(wins)}개 (최소 {int(sc.get('clip_min_seconds', 120))}초, 겹치면 합침)")
    results, cached = [], 0
    for i, w in enumerate(wins, 1):
        frames = grab_frames(cfg, video, frame_times(w), work / "scene" / "frames")
        content = build_content(w, frames, sound_log(sig, w), voice_state(sig, w), transcript_part(segs, w), context)
        h = hashlib.sha256(json.dumps([model, SYSTEM, TOOL, content], ensure_ascii=False).encode()).hexdigest()[:16]
        cp = cache / f"clip_{int(w['start']):06}_{h}.json"
        if cp.exists():
            r = read_json(cp)["result"]
            cached += 1
        else:
            try:
                r, cost = ask_tool(client, SYSTEM, content)
            except CloudError as e:
                print(f"  [{i}/{len(wins)}] {fmt_clock(w['start'])} 실패: {e}")
                continue
            write_json(cp, {"model": model, "result": r, "cost": round(cost, 5)})
        item = {"start": w["start"], "end": w["end"], "score": w["score"], "rank_no": w["rank_no"],
                "windows": w["windows"], **r}
        results.append(item)
        flag = "" if r.get("game_screen", True) else " [게임 밖]"
        print(f"  [{i}/{len(wins)}] #{w['rank_no']:02} {fmt_clock(w['start'])}~{fmt_clock(w['end'])} {r.get('type')} "
              f"{r.get('intensity', 0):.1f} {r.get('title')}{flag}", flush=True)

    results.sort(key=lambda x: x["start"])
    write_json(out / "scenes.json", {"video": str(video), "model": model, "context": context, "items": results})
    txt, srt = [], []
    for n, r in enumerate(results, 1):
        txt.append(f"#{r['rank_no']:02} [{fmt_clock(r['start'])}~{fmt_clock(r['end'])}] {r['type']} / 강도 {r['intensity']:.1f} / "
                   f"확신 {r['confidence']}{'' if r['highlight'] else ' / 하이라이트 아님'}"
                   f"{'' if r['game_screen'] else ' / 게임 밖 화면'}\n  {r['title']}: {r['situation']}\n"
                   f"  근거: " + " / ".join(r.get("evidence", [])))
        srt += [str(n), f"{fmt_srt(r['start'])} --> {fmt_srt(r['end'])}", f"[{r['type']}] {r['title']}",
                r["situation"], ""]
    (out / "scenes.txt").write_text("\n\n".join(txt) + "\n", encoding="utf-8")
    (out / "scenes.srt").write_text("\n".join(srt), encoding="utf-8")
    print(f"상황 유추 {len(results)}개 (저장된 응답 {cached}개), 비용 ${client.cost:.3f}")
    return results, client.cost, wins
