import argparse
import sys
import time
from pathlib import Path

from analyzer.common import dirs, fmt_clock, load_config, read_json
from analyzer.media import load_selection, track_label
from analyzer.merge import run_merge
from analyzer.probe import run_probe
from analyzer.split import run_split
from analyzer.transcribe import run_transcribe


MAIN_HELP = r"""
기본 흐름
  sw all    "영상"      0~2단계: 트랙 선택 → 분할 → 전사 → 합치기(클라우드 검수 포함)
  (대본을 보고 output\<영상이름>\highlights.json 작성)
  sw edit   "영상"      3단계: 하이라이트 mp4 + 원본 복사본 표시
  sw status "영상"      어디까지 했는지 확인

단계별 명령
  probe       0단계  트랙별 음량/말소리/미리보기 → 제외할 트랙 선택 (work\<영상이름>\tracks.json에 저장)
  split       1단계  고른 트랙만 30분 조각(1분 겹침)으로 추출
  transcribe  2단계  whisper.cpp 전사 (BuzzASR + large-v3 합치기, 반복 환각은 대체 모델로 재전사)
  merge       2단계  원본 시간으로 합치기 + 환각 필터 + 클라우드 검수 + 이름 치환표
  all         0~2단계 전부 (끝난 조각은 건너뛰고 이어서)
  cut         3단계  하이라이트만 잘라 이어 붙인 highlights.mp4 (구간마다 챕터)
  mark        3단계  원본 복사본 <영상이름>_marked.mp4에 챕터 + Resolve용 highlights_ranges.srt
  edit        3단계  cut + mark
  status             진행 상황
  models             모델 목록과 현재 설정, 기본 모델 바꾸기 (config.local.toml에 저장)
  scene              장면 분석: 목소리 크기, 비명/웃음, 게임 소리, 화면 변화로 흥분도 높은 후보 구간 찾기

모델 고르기
  sw models                                   목록과 현재 설정
  sw models --model large-v3                  기본 모델을 바꿔서 저장 (계속 적용)
  sw models --second-model none               보조 모델 끄기 (전사 시간 절반, 정확도는 낮아짐)
  sw models --cloud-model claude-haiku-5-5    클라우드 검수 모델 바꾸기
  sw all "영상" --model large-v3               이번 실행만 다른 모델
  모델 이름은 models\ 폴더의 파일 이름 일부(예: large-v3, buzzasr) 또는 .bin 경로. DTW 설정은 이름으로 자동.
  모델을 바꾸면 해당 조각은 다시 전사해요 (기본 모델이 같으면 기본 결과는 재사용).

예시
  sw probe  "D:\Videos\stream.mp4" --exclude 1 3
  sw all    "D:\Videos\stream.mp4"
  sw cut    "D:\Videos\stream.mp4" --pad 10 --only 강력

결과 폴더  output\<영상이름>\
  transcript.txt / .srt / .json   대본 (트랙별 srt도 있음)
  cloud_changes.json, names.json  클라우드 검수 기록, 자동 추출 이름 후보
  highlights.json                 하이라이트 목록 (rank: 강력 / 쓸만 / 주의)
  highlights.mp4                  cut 결과
  <영상이름>_marked.mp4           mark 결과 (원본은 그대로)
  highlights_ranges.srt           Resolve: File > Import > Subtitle → 타임라인 0초에 놓으면 구간이 막대로 보임

명령별 자세한 옵션: sw <명령> -h      설정: config.toml      설명서: README.md
"""

SUB_HELP = {
    "probe": "예시\n  sw probe \"영상\"                 # 해석 후 제외할 트랙을 물어봐요\n"
             "  sw probe \"영상\" --exclude 1 3    # 묻지 않고 1, 3번 제외\n"
             "  sw probe \"영상\" --no-preview     # 미리보기 없이 빠르게",
    "split": "예시\n  sw split \"영상\"\n  sw split \"영상\" --force   # 트랙 선택을 바꾼 뒤 다시 자르기",
    "transcribe": "예시\n  sw transcribe \"영상\"           # 끝난 조각은 건너뛰고 이어서\n"
                  "  sw transcribe \"영상\" --force   # 처음부터 다시 전사",
    "merge": "클라우드 검수([cloud_review])가 켜져 있으면 Claude API를 써요 (3시간 영상 약 $0.5).\n"
             "같은 대본으로 다시 돌리면 저장된 응답을 써서 무료예요.\n\n예시\n  sw merge \"영상\"",
    "all": "예시\n  sw all \"영상\"                 # 트랙을 아직 안 골랐으면 probe부터\n"
           "  sw all \"영상\" --exclude 1 3    # 트랙 선택까지 한 번에\n"
           "  sw all \"영상\" --reselect       # 이미 고른 트랙을 다시 고르기\n"
           "  sw all \"영상\" --force          # 분할·전사를 처음부터 다시",
    "status": "예시\n  sw status \"영상\"",
    "scene": "말이 없어도 긴박한 장면(쫓김, 비명, 위험 소리)을 찾는 기능의 1단계예요.\n"
             "트랙별 음량, 소리 분류(CED: 비명/웃음/포효/폭발 등), 화면 변화를 재서 5초마다 흥분도를 매기고\n"
             "높은 구간을 output\\<영상이름>\\scene_candidates.txt / .json / .srt 로 저장해요. 무료(로컬).\n"
             "트랙 역할(목소리/게임 소리/섞인 소리)은 probe 결과로 자동 추정해요. 측정한 신호는 저장돼서 다시 돌리면 바로 끝나요.\n\n"
             "예시\n  sw scene \"영상\"\n  sw scene \"영상\" --top 20\n  sw scene \"영상\" --export 20   # 상위 20개를 scene_review.mp4 + checklist.csv로\n  sw scene \"영상\" --game 3",
    "models": "옵션 없이 실행하면 목록만 보여주고, 옵션을 주면 config.local.toml에 저장해서 계속 적용해요.\n"
              "한 번만 다른 모델로 돌리려면 transcribe/all/merge에 같은 옵션을 붙이세요.\n\n"
              "예시\n  sw models\n  sw models --model large-v3\n  sw models --second-model none\n"
              "  sw models --fallback-model large-v3\n  sw models --cloud-model claude-sonnet-5-5",
    "cut": "output\\<영상이름>\\highlights.json의 구간을 잘라 highlights.mp4로 이어 붙여요.\n"
           "\"주의\" 항목은 빠지고, 구간마다 GPU로 다시 인코딩해요. 오디오 트랙은 모두 유지.\n\n"
           "예시\n  sw cut \"영상\"                # 앞뒤 여유 2초\n"
           "  sw cut \"영상\" --pad 10       # 앞뒤 여유 10초\n"
           "  sw cut \"영상\" --only 강력    # 강력 추천만 → highlights_강력.mp4",
    "mark": "원본을 재인코딩 없이 복사해서 하이라이트 위치를 챕터로 넣어요 (원본은 그대로, 원본만큼 용량 필요).\n"
            "Resolve에서는 highlights_ranges.srt를 File > Import > Subtitle로 불러와 타임라인 0초에 놓으세요.\n\n"
            "예시\n  sw mark \"영상\"",
    "edit": "예시\n  sw edit \"영상\"\n  sw edit \"영상\" --pad 5 --only 강력",
}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    raw = argparse.RawDescriptionHelpFormatter
    p = argparse.ArgumentParser(
        prog="sw", formatter_class=raw,
        description="방송 영상 전사 + 하이라이트 편집 파이프라인",
        epilog=MAIN_HELP)
    p.add_argument("--config", help="설정 파일 경로 (기본: config.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, desc in [("probe", "0단계: 트랙 해석 + 제외할 트랙 선택"),
                       ("split", "1단계: 고른 트랙만 30분 조각으로 추출"),
                       ("transcribe", "2단계: Whisper 전사"),
                       ("merge", "2단계: 원본 시간으로 합치기"),
                       ("all", "0~2단계 전부 실행"),
                       ("status", "어디까지 했는지 확인"),
                       ("cut", "3단계: 하이라이트만 잘라 이어 붙인 mp4"),
                       ("mark", "3단계: 원본 복사본에 하이라이트 챕터 + Resolve용 구간 자막"),
                       ("edit", "3단계: cut + mark"),
                       ("models", "모델 목록과 현재 설정 보기 / 기본 모델 바꾸기"),
                       ("scene", "장면 분석 M1: 목소리/게임 소리/화면 신호로 흥분도 높은 후보 구간 찾기")]:
        sp = sub.add_parser(name, help=desc, description=desc, epilog=SUB_HELP.get(name, ""), formatter_class=raw)
        if name != "models":
            sp.add_argument("video", help="원본 영상 경로 (띄어쓰기가 있으면 따옴표로 감싸기)")
        once = "" if name == "models" else " (이번 실행만)"
        if name in ("probe", "transcribe", "all", "models"):
            sp.add_argument("--model", metavar="이름", help="기본 받아쓰기 모델" + once)
        if name in ("transcribe", "all", "models"):
            sp.add_argument("--second-model", metavar="이름", help="보조 모델, none이면 끄기" + once)
            sp.add_argument("--fallback-model", metavar="이름", help="반복 환각 대체 모델, none이면 끄기" + once)
        if name in ("merge", "all", "models"):
            sp.add_argument("--cloud-model", metavar="이름", help="클라우드 검수 Claude 모델" + once)
        if name in ("probe", "all"):
            sp.add_argument("--exclude", nargs="*", type=int, metavar="N",
                            help="제외할 트랙 번호 (예: --exclude 1 5, 아무것도 제외 안 하려면 --exclude 만)")
            sp.add_argument("--no-preview", action="store_true", help="트랙 해석 때 전사 미리보기 생략 (빠름)")
        if name == "all":
            sp.add_argument("--reselect", action="store_true", help="이미 고른 트랙이 있어도 다시 고르기")
        if name in ("split", "transcribe", "all"):
            sp.add_argument("--force", action="store_true", help="기존 결과를 무시하고 다시 만들기")
        if name == "scene":
            sp.add_argument("--top", type=int, help="후보 구간 개수 (기본 40)")
            sp.add_argument("--game", type=int, metavar="N", help="게임 소리 트랙 번호 지정 (자동 추정을 덮어씀)")
            sp.add_argument("--mixed", type=int, metavar="N", help="전체 섞인 소리 트랙 번호 지정")
            sp.add_argument("--no-tags", action="store_true", help="소리 분류(CED) 생략 (빠름, 정확도 낮음)")
            sp.add_argument("--force", action="store_true", help="측정한 신호를 버리고 다시 측정")
            sp.add_argument("--infer", type=int, nargs="?", const=10, metavar="N",
                            help="M2: 흥분도 상위 N개(기본 10)를 최소 2분 클립으로 잘라 Claude로 상황 유추 (유료, 클립당 약 3센트)")
            sp.add_argument("--context", help="게임 이름이나 상황 설명 (상황 유추 정확도가 올라가요)")
            sp.add_argument("--export", type=int, nargs="?", const=20, metavar="N",
                            help="흥분도 상위 N개(기본 20)를 확인용 영상 + 체크리스트로 꺼내기")
        if name in ("cut", "mark", "edit"):
            sp.add_argument("--highlights", help="하이라이트 목록 (기본: output\\<영상이름>\\highlights.json)")
        if name in ("cut", "edit"):
            sp.add_argument("--pad", type=float, default=2.0, help="구간 앞뒤 여유(초), 기본 2")
            sp.add_argument("--only", help="이 등급만 (예: 강력)")
    a = p.parse_args()

    cfg = load_config(a.config)
    picks = dict(model=getattr(a, "model", None), second=getattr(a, "second_model", None),
                 fallback=getattr(a, "fallback_model", None), cloud=getattr(a, "cloud_model", None))
    if a.cmd == "models":
        from analyzer.models import apply_overrides, save_local, show_models
        changed = apply_overrides(cfg, **picks)
        if changed:
            t = cfg["transcribe"]
            keys = {"model": ["model", "dtw_preset"], "second_model": ["second_model", "second_dtw"],
                    "fallback_model": ["fallback_model", "fallback_dtw"]}
            upd = {}
            for k in changed:
                if k == "cloud":
                    upd.setdefault("cloud_review", {})["model"] = cfg["cloud_review"]["model"]
                else:
                    upd.setdefault("transcribe", {}).update({x: t[x] for x in keys[k]})
            print(f"저장했어요: {save_local(upd)}\n")
        show_models(cfg)
        return
    if not Path(a.video).is_file():
        raise SystemExit(f"영상 파일을 찾을 수 없어요: {a.video}")
    if any(v is not None for v in picks.values()):
        from analyzer.models import apply_overrides
        apply_overrides(cfg, **picks)
    force = getattr(a, "force", False)
    exclude = getattr(a, "exclude", None)
    preview = False if getattr(a, "no_preview", False) else None
    t0 = time.time()

    if a.cmd == "scene":
        from analyzer.scene.signals import load_roles, run_signals
        from analyzer.scene.windows import run_windows
        if a.top:
            cfg.setdefault("scene", {})["top"] = a.top
        roles, _ = load_roles(cfg, a.video, a.game, a.mixed)
        names = {"voice": "목소리", "game": "게임 소리", "mixed": "섞인 소리", "silent": "안 씀"}
        print("== 장면 분석: 신호 측정 ==")
        print("트랙 역할: " + ", ".join(f"{track_label(int(n))} {names[r]}" for n, r in sorted(roles.items())))
        if "game" not in roles.values():
            print("  (게임 소리 전용 트랙이 없어서 섞인 소리 트랙으로 대신해요. 지정하려면 --game N)")
        sig = run_signals(cfg, a.video, roles, force=a.force, tags=not a.no_tags)
        print("\n== 장면 분석: 후보 구간 ==")
        wins, f, _ = run_windows(cfg, a.video, sig)
        out = dirs(cfg, a.video)[1]
        print(f"후보 {len(wins)}개 (신호: {', '.join(f)})")
        for w in sorted(wins, key=lambda x: -x["score"])[:5]:
            print(f"  [{fmt_clock(w['start'])}~{fmt_clock(w['end'])}] {w['score']:.2f} "
                  f"{', '.join(w['reasons'])}" + (f" / {', '.join(w['labels'][:3])}" if w["labels"] else ""))
        print(f"결과: {out / 'scene_candidates.txt'} (+ .json, .srt)")
        if a.infer:
            from analyzer.scene.infer import run_infer
            print(f"\n== 상황 유추: 상위 {a.infer}개 ==")
            _, _, clips = run_infer(cfg, a.video, a.infer, a.context)
            if not a.export:
                from analyzer.scene.windows import export_review
                print("\n== 같은 범위로 클립 만들기 ==")
                _, csvp = export_review(cfg, a.video, clips=clips)
                print(f"체크리스트: {csvp}")
            print(f"결과: {out / 'scenes.txt'} (+ .json, .srt)")
        if a.export:
            from analyzer.scene.windows import export_review
            print(f"\n== 확인용으로 꺼내기: 상위 {a.export}개 ==")
            mp4, csvp = export_review(cfg, a.video, a.export)
            print(f"체크리스트: {csvp}")
        print(f"\n총 소요 시간: {fmt_clock(time.time() - t0)}")
        return
    if a.cmd == "status":
        show_status(cfg, a.video)
        return
    if a.cmd in ("cut", "mark", "edit"):
        from analyzer.edit import run_cut, run_mark
        hp = a.highlights or dirs(cfg, a.video)[1] / "highlights.json"
        if a.cmd in ("cut", "edit"):
            print("== 3단계: 하이라이트 컷편집 ==")
            run_cut(cfg, hp, a.pad, a.only)
        if a.cmd in ("mark", "edit"):
            print("\n== 3단계: 원본 복사본에 표시 ==")
            run_mark(cfg, hp)
        print(f"\n총 소요 시간: {fmt_clock(time.time() - t0)}")
        return

    if a.cmd == "probe":
        print("== 0단계: 트랙 해석 ==")
        run_probe(cfg, a.video, exclude, preview)
    elif a.cmd == "all":
        saved = load_selection(cfg, a.video)
        if saved and exclude is None and not a.reselect:
            print(f"== 0단계: 이전에 고른 트랙 사용 ({', '.join(track_label(n) for n in saved)}) ==")
            print("   다시 고르려면 --reselect")
        else:
            print("== 0단계: 트랙 해석 ==")
            run_probe(cfg, a.video, exclude, preview)

    if a.cmd in ("split", "all"):
        print("\n== 1단계: 분할 ==")
        run_split(cfg, a.video, force)
    if a.cmd in ("transcribe", "all"):
        print("\n== 2단계: 전사 ==")
        run_transcribe(cfg, a.video, force)
    if a.cmd in ("merge", "all"):
        print("\n== 2단계: 합치기 ==")
        run_merge(cfg, a.video)

    print(f"\n총 소요 시간: {fmt_clock(time.time() - t0)}")


def show_status(cfg, video):
    work, out = dirs(cfg, video)
    def mark(ok):
        return "[완료]" if ok else "[ -- ]"
    sel = load_selection(cfg, video)
    print(f"영상: {video}")
    print(f"{mark(bool(sel))} 0단계 트랙 선택" + (f": {', '.join(track_label(n) for n in sel)}" if sel else ""))
    chunks = read_json(work / "chunks.json") if (work / "chunks.json").exists() else None
    print(f"{mark(bool(chunks))} 1단계 분할" + (f": 조각 {len(chunks['chunks'])}개" if chunks else ""))
    if chunks:
        need = [(r, c["index"]) for r in chunks["tracks"] for c in chunks["chunks"]]
        done = sum((work / "transcript" / r / f"chunk_{i:02}.json").exists() for r, i in need)
        print(f"{mark(done == len(need))} 2단계 전사: {done}/{len(need)} 조각")
    else:
        print(f"{mark(False)} 2단계 전사")
    tj = out / "transcript.json"
    info = ""
    if tj.exists():
        d = read_json(tj)
        info = f": 문장 {len(d['segments'])}개"
        if d.get("cloud_review"):
            info += f", 클라우드 검수 ${d['cloud_review'].get('cost_usd', 0):.2f}"
    print(f"{mark(tj.exists())} 2단계 합치기{info}")
    hp = out / "highlights.json"
    n = len(read_json(hp)["items"]) if hp.exists() else 0
    print(f"{mark(hp.exists())} 하이라이트 목록" + (f": {n}개" if n else " (highlights.json 없음)"))
    print(f"{mark((out / 'highlights.mp4').exists())} 3단계 컷편집 (highlights.mp4)")
    print(f"{mark((out / f'{Path(video).stem}_marked.mp4').exists())} 3단계 원본 표시 (_marked.mp4, highlights_ranges.srt)")
    print(f"결과 폴더: {out}")


if __name__ == "__main__":
    main()
