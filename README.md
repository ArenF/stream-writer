# stream-writer (전사 + 하이라이트 편집)

2~3시간짜리 방송 녹화 파일에서 마이크와 디스코드 음성을 받아쓰고,
원본 영상 기준 타임스탬프가 붙은 자막과 대본을 만들어요.
Python 표준 라이브러리만 쓰고, 작업 환경은 [uv](https://docs.astral.sh/uv/)로 관리해요.

## 폴더 구성

```
stream-writer
├─ pyproject.toml        프로젝트 정보, 명령(sw) 등록
├─ uv.lock               uv 잠금 파일
├─ run.py                uv 없이 실행할 때 (py run.py ...)
├─ sw.cmd                어디서나 sw로 실행 (이 폴더를 PATH에 추가)
├─ config.toml           설정
├─ config.local.toml     개인 설정 (선택, git에 안 올라감)
├─ analyzer\             코드 (cli, probe, split, transcribe, merge, cloudjudge, edit)
├─ tests\                로직 테스트
├─ tools\*.py            보조 스크립트 (모델 비교, 다시 합치기, 어휘 수정)
├─ tools\ffmpeg\         ffmpeg, ffprobe (9.1 essentials)
├─ tools\whisper\        whisper.cpp CUDA 빌드 (whisper-cli, VAD 도구, CUDA DLL)
├─ models\               BuzzASR(기본), large-v3(대체), turbo/komixv2(비교용), Silero VAD
├─ input\                원본 영상 넣는 곳 (다른 경로도 가능)
├─ work\<영상이름>\       중간 결과 (지워도 다시 만들 수 있음)
└─ output\<영상이름>\     최종 결과
```

## 설치

```powershell
git clone https://github.com/ArenF/stream-writer
cd stream-writer
uv sync                 # .venv 만들기 + sw 명령 등록 (외부 패키지 없음)
uv run sw -h            # 도움말
```

uv가 없으면 `winget install astral-sh.uv`로 설치해요. uv 없이 `py run.py ...`로도 돌아가요 (Python 3.11 이상).

저장소에는 코드만 있고, 용량이 큰 실행 파일과 모델은 빠져 있어요. 아래를 직접 넣어주세요.

1. `tools\ffmpeg\` : ffmpeg.exe, ffprobe.exe ([gyan.dev](https://www.gyan.dev/ffmpeg/builds/) essentials 빌드)
2. `tools\whisper\` : [whisper.cpp](https://github.com/ggml-org/whisper.cpp) CUDA 빌드
   (whisper-cli.exe, whisper-vad-speech-segments.exe, CUDA DLL)
3. `models\` : `ggml-large-v3.bin`, `ggml-silero-v5.1.2.bin`, BuzzASR 한국어 ggml (`ggml-buzzasr-korean.bin`)
   - BuzzASR ggml은 어휘 영역이 깨져 있으면 `uv run tools\fix_vocab.py`로 large-v3 어휘로 바꿔요 (아래 '모델 파일 메모').
   - 경로와 모델 이름은 `config.toml`에서 바꿀 수 있어요.
4. 클라우드 검수를 쓰려면 Windows 사용자 환경변수 `ANTHROPIC_API_KEY` (안 쓰면 `[cloud_review] enabled = false`)

### 개인 설정 (`config.local.toml`)

이름 치환표나 `initial_prompt`처럼 개인적인 값은 `config.local.toml`에 적어요.
`config.toml`과 같은 형식이고, 적은 항목만 덮어써요. `.gitignore`에 들어 있어서 저장소에 안 올라가요.

```toml
[names]
replace = { "철쑤님" = "철수님" }
```

## 사용법

```powershell
uv run sw probe "D:\Videos\stream.mkv"    # 트랙 해석 + 제외할 트랙 선택
uv run sw all   "D:\Videos\stream.mkv"    # 분할 + 전사 + 합치기 (트랙을 안 골랐으면 probe부터)
```

probe는 트랙마다 음량, 말소리 비율, 전사 미리보기를 보여주고 제외할 트랙 번호를 물어봐요.
말소리가 거의 없는 트랙은 '제외 추천'으로 표시되고, 엔터만 누르면 추천대로 제외해요.
고른 트랙은 `work\<영상이름>\tracks.json`에 저장돼서 다음부터는 다시 묻지 않아요.

```powershell
uv run sw probe "영상" --exclude 1 4    # 묻지 않고 1, 4번 제외
uv run sw probe "영상" --no-preview     # 미리보기 없이 빠르게
uv run sw all   "영상" --reselect      # 이미 고른 트랙을 다시 고르기
```
트랙 선택을 바꾼 뒤 split을 다시 하려면 `--force`를 붙여주세요.

단계별로 따로 돌릴 수도 있어요: `probe` → `split` → `transcribe` → `merge`
중간에 꺼져도 다시 실행하면 끝난 조각은 건너뛰고 이어서 해요. 처음부터 다시 하려면 `--force`.

### 3단계: 하이라이트 영상 만들기

`output\<영상이름>\highlights.json`(하이라이트 목록)이 있으면:

```powershell
uv run sw cut    "영상"              # 하이라이트만 잘라 이어 붙인 highlights.mp4 (구간마다 챕터)
uv run sw cut    "영상" --pad 10     # 구간 앞뒤 여유 10초 (기본 2초)
uv run sw cut    "영상" --only 강력  # 강력 추천만 → highlights_강력.mp4
uv run sw mark   "영상"              # 원본 복사본 <영상이름>_marked.mp4 에 챕터 + highlights_ranges.srt
uv run sw edit   "영상"              # cut + mark
uv run sw status "영상"              # 어디까지 했는지
```

- `cut`은 구간마다 GPU(NVENC)로 다시 인코딩해서 정확한 위치에서 잘라요. 오디오 트랙은 원본처럼 모두 유지해요.
- `mark`는 재인코딩 없이 복사해요 (3시간 영상 약 1분, 원본만큼 용량 필요). 원본은 건드리지 않아요.
- Resolve에서 앞뒤를 직접 늘리고 싶으면: 원본을 타임라인에 올리고 `File > Import > Subtitle`로
  `highlights_ranges.srt`를 불러와 타임라인 0초에 놓으면 자막 트랙에 하이라이트 구간이 막대로 보여요.
- `highlights.json` 형식:
  ```json
  {"video": "D:\\Videos\\stream.mp4", "fps": 60, "duration": 6027.48,
   "items": [{"rank": "강력", "start": "0:01:20", "end": "0:05:09", "title": "제목", "note": "메모"}]}
  ```
  `rank`는 강력 / 쓸만 / 주의. "주의"는 cut에서 빠지고 mark에는 표시만 돼요.

이 폴더를 PATH에 넣으면 `sw.cmd`로 어디서나 `uv run` 없이 `sw status "영상"`처럼 쓸 수 있어요.

### 모델 고르기

```powershell
uv run sw models                                 # 모델 파일 목록과 현재 설정
uv run sw models --model large-v3                # 기본 모델 바꾸기 (config.local.toml에 저장, 계속 적용)
uv run sw models --second-model none             # 보조 모델 끄기 (전사 시간 약 절반, 정확도는 낮아짐)
uv run sw models --fallback-model large-v3       # 반복 환각 대체 모델
uv run sw models --cloud-model claude-sonnet-5-5 # 클라우드 검수 모델
uv run sw all "영상" --model large-v3 --second-model none   # 이번 실행만 다른 모델
```

- 모델 이름은 `models\` 폴더 파일 이름의 일부(`large-v3`, `buzzasr`, `turbo` 등) 또는 `.bin` 경로예요.
- 단어 시간 정밀 설정(DTW)은 모델 이름을 보고 자동으로 맞춰요. 모르는 모델이면 DTW 없이 돌려요.
- 모델을 바꾸면 그 모델로 다시 전사해요. 기본 모델이 그대로면 기본 결과는 재사용하고 보조 모델만 다시 돌려요.
- 클라우드 모델을 바꾸면 저장된 응답을 못 써서 API 비용이 다시 나가요.

### 장면 분석 (`sw scene`, 개발 중: M1)

말이 별로 없는 긴박한 장면(쫓김, 비명, 위험 소리)을 찾는 기능이에요.

```powershell
uv run sw scene "영상"            # 흥분도 높은 후보 구간 40개
uv run sw scene "영상" --top 20
uv run sw scene "영상" --game 3   # 게임 소리 트랙 직접 지정
uv run sw scene "영상" --export 20  # 상위 20개를 확인용으로 꺼내기
```

`--export`는 `output\<영상이름>\scene_review\`에 만들어요.
- `clips\` 장면마다 따로 자른 클립 (`01 [1-31-35] 화면 변화+위험 소리.mp4`처럼 흥분도 순위와 원본 위치가 이름에 붙어요)
- `scene_review.mp4` 전부 시간순으로 이어 붙인 영상 (장면마다 챕터)
- `checklist.csv` 장면 목록. 엑셀로 열어 판정(긴박/웃김/평범/틀림)을 적을 수 있어요

- 트랙 역할은 probe 결과로 자동 추정해요: 전사에 고른 트랙 = 목소리, 말소리가 거의 없는 트랙 = 게임 소리, 나머지 = 섞인 소리.
- 측정하는 신호 (모두 로컬, 무료)
  - 트랙별 1초 음량 (ffmpeg)
  - 소리 분류: [ced.cpp](https://github.com/localai-org/ced.cpp) + CED-base (AudioSet 527종). 목소리 트랙은 비명/웃음/고함/헐떡임, 게임 트랙은 포효/폭발/경보/긴박한 음악 등
  - 화면 변화 (ffmpeg scene score, CUDA 디코딩)
- 각 신호를 주변 5분 대비 얼마나 튀는지로 바꾸고, 영상 안 순위로 맞춘 뒤 목소리 쪽에 가중치를 둬서 5초마다 흥분도를 매겨요.
- 결과: `output\<영상이름>\scene_candidates.txt / .json / .srt` (srt는 Resolve 구간 자막으로 쓸 수 있어요)
- 측정한 신호는 `work\<영상이름>\scene\signals.json`에 저장돼서 가중치만 바꿔 다시 돌리면 바로 끝나요 (`config.toml`의 `[scene] weights`).
- 설치: `tools\ced\ced.dll` (ced.cpp 릴리스의 `lib-win-cpu-x64`), `models\ced-base-f16.gguf` ([mudler/ced-gguf](https://huggingface.co/mudler/ced-gguf))
- 기존 하이라이트와 비교: `uv run tools\eval_scene.py "영상" 20 40`

#### 상황 유추 (M2, `--infer`)

```powershell
uv run sw scene "영상" --infer 10 --context "게임 이름: 어떤 게임인지 한 줄 설명"
```

흥분도 상위 N개 구간을 **최소 2분 클립**으로 만들고(짧으면 가장 튄 시점을 가운데 두고 앞뒤로 늘림, 겹치면 합침),
클립마다 아래를 모아 Claude(클라우드 검수와 같은 API 키)에 보내 무슨 상황인지 판단을 받아요.
같은 범위의 클립 파일도 `scene_review\clips\`에 만들어져서 판단과 영상을 바로 맞춰 볼 수 있어요.
- 화면 캡처: 15초에 1장 (2분 클립이면 8장, 최대 12장, 가장 튄 시점 포함, 가로 768px)
- 소리 기록 (CED 결과를 시간순 글로, "자주 틀리는 참고 정보"라고 알려줘요)
- 목소리 크기 변화, 대본(앞뒤 10초 포함)

결과는 `report_scene` 도구 형식으로 받아요: 제목, 상황 설명, 종류(추격/전투/공포·깜짝/성공/실패·사망/웃긴 대화/혼란/게임 밖 화면/평범),
강도, 게임 화면 여부, 근거, 확신도, 하이라이트 여부. `output\<영상이름>\scenes.txt / .json / .srt`에 저장돼요.
- 비용: 클립당 약 2센트 (Sonnet 5.5 기준, 클립 9개 약 $0.19). 최소 길이는 `[scene] clip_min_seconds`. 응답은 `work\<영상>\scene\cloud\`에 저장돼서 다시 돌리면 무료.
- `--context`나 `config.toml`의 `[scene] context`에 게임 설명을 넣으면 정확도가 올라가요.

## 처리 과정

| 단계 | 하는 일 |
|---|---|
| probe | 트랙별 샘플(20/50/80% 지점)로 음량, 말소리 비율, 전사 미리보기 → 제외할 트랙 선택 |
| split | 영상을 한 번 읽어 고른 트랙만 전체 WAV로 뽑고, 30분 조각(1분 겹침)으로 자름 |
| transcribe | 조각마다: VAD로 말소리 구간 찾기 → 말소리만 이어 붙이기 → whisper.cpp(GPU, DTW 단어 시간) 전사 → 단어 시간을 원래 위치로 되돌리기 → 문장 나누기 |
| merge | (클라우드 검수 켜짐: 두 모델이 다르게 들은 곳을 Claude가 트랙 전체 대본으로 골라 다시 합치기) → 조각 시작 시간을 더해 원본 시간으로 보정, 겹침 중복 제거, 환각/반복 필터, 화자 합치기 |

## 결과물 (`output\<영상이름>\`)

- `transcript.txt` 사람이 읽는 전체 대본 `[1:05:10] TRACK 2: ...`
- `transcript.srt` 트랙 표시가 붙은 전체 자막
- `transcript_track2.srt` ... 트랙별 자막 (Resolve에 따로 올릴 때)
- `transcript.json` 단어 단위 시간과 신뢰도까지 포함한 전체 데이터 (다음 단계 입력). 클라우드 검수 요약은 `cloud_review`
- `cloud_changes.json` 클라우드 검수가 확신도 규칙과 다르게 고른 곳 (기본/보조 후보, 규칙 선택, 클라우드 선택). 검토용
- `names.json` 대본에서 자동으로 뽑은 등장 이름/게임/용어와 받아쓰기 변형 (이름 사전 후보)

## 주요 설정 (`config.toml`)

- `[probe]` 샘플 지점, 샘플 길이, 미리보기 여부, 제외 추천 기준.
- `model` 기본은 `ggml-buzzasr-korean.bin` (large-v3 한국어 파인튜닝). 샘플 비교에서 정확도 1위.
  - `fallback_model` 기본 모델이 반복 환각에 빠진 구간만 `ggml-large-v3.bin`으로 다시 전사해요.
    앞뒤 30초(`fallback_pad`)를 붙여 전사하고 가운데만 가져와요. 끄려면 `""`.
  - `second_model` 보조 모델(large-v3)로 전체를 한 번 더 전사해서 단어 단위로 합쳐요.
    두 모델이 같게 적은 단어는 확정, 다른 구간은 확신도 높은 쪽. 보조 모델이 놓친 말은 남기고,
    보조 모델의 반복은 안 가져와요. 샘플 20개 지점: 단독 10~11 → 합치기 17. 전사 시간은 약 2배.
    단어마다 `src`(both/base/second)가 `transcript.json`에 남아요.
    두 모델 원래 결과는 `work\<영상>\transcript\...\chunk_xx.json`의 `candidates`에 있고,
    규칙을 바꾼 뒤 `uv run tools/recombine.py <영상이름>` → `uv run sw merge <영상>`으로 전사 없이 다시 합칠 수 있어요.
  - turbo는 영어 환각이 나와서, komixv2-medium은 문장 누락이 많아서 비추천이에요.
- `max_context = 3` 앞 문장 참고 개수. 0이면 반복 환각(우쭈쭈 ×25), 16이면 다시 반복 환각이 나와서 3으로 정했어요.
- `initial_prompt`는 효과가 없어요. `max_context = 0`이면 무시되고, 프롬프트를 계속 넣는 옵션은 오히려 품질이 나빠졌어요.
  이름 오인식은 나중에 치환 목록으로 고칠 예정이에요.
- `split_gap`, `max_sentence_sec` 문장을 나누는 기준.
- `[filter]` 환각(무음에서 없는 말을 지어내는 현상)과 반복 문장 필터.
  `max_inner_repeats` 한 문장 안에서 같은 단어/글자 반복은 이만큼만 남겨요 (흐허허허... → 흐허허허허).

## 클라우드 검수 (`[cloud_review]`)

두 모델이 다르게 들은 곳을 Claude(기본 Sonnet 5.5)가 트랙 전체 대본의 흐름을 보고 골라요.

- 다른 곳을 `[번호: A=… / B=…]`로 표시한 트랙 전체 대본을 A/B 순서를 바꿔 **두 번** 물어요.
  두 번 다 같은 답인 곳만 그 선택을 쓰고, 나머지는 확신도 규칙 그대로예요 (순서 편향 방지).
- 구어체, 욕설, 감탄사를 표준어로 바꾸지 말라고 지시해요. 띄어쓰기·문장부호만 다른 곳은 묻지 않아요.
- 검증: 샘플 밖 구간 40곳 직접 판정에서 맞음 8 / 틀림 0 (로컬 EXAONE은 5 / 7).
  20개 지점 채점: 규칙 15 → 16/20. 남은 실패 4개는 두 모델이 똑같이 잘못 들은 곳이라 고르기로는 못 고쳐요.
- 조각 경계 보강: 30분 조각이 겹치는 1분 구간에서는 담당 조각의 두 모델이 똑같이 들은 말이라도
  옆 조각이 다르게 들었으면 괄호로 물어봐요 (예: 0:30:00 홈은 → 후문).
- 비용: 3시간 영상 1개에 약 $0.4 (실측: 고르기+이름 추출 $0.31, 수정 목록 $0.09). Anthropic API 크레딧에서 빠져요.
  응답은 `work\<영상>\cloud\`에 캐시돼서 같은 대본으로 merge를 다시 돌리면 비용이 안 나가요.
- API 키: Windows **사용자 환경변수** `ANTHROPIC_API_KEY`에 넣어요 (새 터미널을 안 열어도 읽어요).
  키는 채팅, 설정 파일, 코드에 절대 적지 마세요.
- 키가 없거나 호출이 실패하면 경고만 출력하고 확신도 규칙 결과로 계속 진행해요.
- `fix_enabled` (기본 켜짐) 두 모델이 똑같이 잘못 들은 곳을 대본 전체 흐름으로 고쳐요.
  예: 발음이 비슷하게 잘못 들린 닉네임 → 실제 닉네임, 선전등 → 손전등, 뽕역 → 폭력.
  구어체, 비속어, 줄임말, 사투리는 안 건드려요. 3시간 영상 약 25곳, 약 $0.09.
  대본을 120줄씩 나눠 보내는 방식도 시험했는데, 더 많이 찾는 대신 근처 단어로 끌려가거나(정문 → 후문)
  없는 말을 지어내는(개코멘트 → 렙터) 수정이 섞여서 쓰지 않아요.
- `save_names` 등장 이름 자동 추출 → `names.json`. 한 번 더 호출해요 (약 $0.02).
- `context` 상황 설명을 바꾸고 싶을 때. 비우면 "게임 방송, 디스코드 여러 명 대화".
- 끄려면 `enabled = false`.

## 이름 치환표 (`[names]`)

확정된 닉네임의 받아쓰기 변형을 merge 마지막에 항상 바꿔요. 무료이고 클라우드 검수를 꺼도 적용돼요.
`replace = { "철쑤님" = "철수님" }`처럼 적어요. 단어 안의 글자를 그대로 바꾸니 너무 짧게 적지 마세요.
실제 닉네임은 `config.local.toml`에 적는 걸 권장해요.

## 설계 메모

긴 오디오를 통째로 넣으면 Whisper가 같은 문장을 끝없이 반복하는 환각에 빠지기 쉬워요. 그래서:

- 30분 조각: 한 번 꼬여도 다음 조각에서 리셋
- 앞 문장 참고 줄이기 (`max_context = 3`)
- 반복 환각 구간은 다른 모델로 다시 전사
- 말소리만 전사: 무음/음악 구간에서 문장을 지어내지 않음
- 트랙을 골라서 사용: 필요 없는 트랙(배경 음악, 통합 트랙 등)을 빼고 전사
- 반복 필터: 그래도 남는 연속 반복 제거

## 모델 파일 메모

BuzzASR, komixv2는 다른 사람이 ggml로 변환해 올린 파일인데, 어휘 영역에 특수 토큰(`<|0.00|>` 등)이
글자로 들어가 있어서 결과에 `<|3.16|>` 같은 게 섞이고 단어 시간이 몇 초씩 밀렸어요.
가중치는 정상이라 `large-v3`의 어휘 영역으로 바꿔 끼워서 고쳤어요 (`tools\fix_vocab.py`).
고친 뒤 단어 시간 차이는 large-v3 대비 중앙값 0.02~0.03초예요.

## 문제 해결

- **마이크 전사에 디스코드 말이 섞임**: 스피커로 들으면 마이크에 소리가 번져요. 헤드폰 사용을 권장해요.
- **실패한 조각 확인**: `work\<영상이름>\logs\` 에 조각별 whisper.cpp 로그가 남아요.
- **클라우드 검수 건너뜀**: merge 출력에 이유가 나와요 (API 키 없음, HTTP 오류 등). 크레딧 잔액은 platform.claude.com에서 확인.
- **용량**: 3시간 영상 기준 `work\` 에 WAV 약 2GB. 다 끝나면 `work\<영상이름>\audio\`는 지워도 돼요.

## 테스트

```powershell
uv run python -m unittest discover tests
```

## 라이선스

[MIT](LICENSE)
