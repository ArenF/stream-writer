import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from analyzer.common import load_config, read_json, write_json
from analyzer.combine import combine_words
from analyzer.transcribe import build_sentences, flat_words

cfg = load_config(); t = cfg["transcribe"]
n = 0
for f in sorted((ROOT / "work" / sys.argv[1] / "transcript").glob("*/chunk_*.json")):
    d = read_json(f)
    if "candidates" not in d:
        continue
    words, stats = combine_words(flat_words(d["candidates"]["base"]), flat_words(d["candidates"]["second"]),
                                 t.get("second_insert_prob", 0.9))
    d["segments"] = build_sentences(words, t["split_gap"], t["max_sentence_sec"])
    d["combine_stats"] = stats
    write_json(f, d); n += 1
    print(f.parent.name, f.name, stats)
print(f"{n}개 조각 다시 합침. 이제 py run.py merge 로 결과를 저장하세요.")
