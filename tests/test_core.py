import json
"""외부 도구 없이 돌아가는 핵심 로직 테스트: python -m unittest discover tests"""
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analyzer.common import fmt_clock, fmt_srt
from analyzer.merge import (collapse_repeats, drop_repeats, is_hallucination, merge_source,
                            owned_range)
from analyzer.probe import parse_track_list, recommend_exclude
from analyzer.split import plan_chunks, slice_wav
from analyzer.transcribe import (build_sentences, build_speech_wav, fix_bytes, is_loop, loop_spans,
                                 map_word, parse_words, remap_words)

FLT = {"drop_always": [r"한글\s*자막", r"자막\s*(by|제공|협찬)"],
       "drop_if_low_conf": ["시청해주셔서 감사합니다"],
       "min_avg_prob": 0.35, "max_repeats": 2}


def seg(start, end, text, p=0.8):
    return {"start": start, "end": end, "text": text, "avg_prob": p}


def make_wav(path, seconds, sr=16000, value=1000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(value.to_bytes(2, "little", signed=True) * int(seconds * sr))


class TestTime(unittest.TestCase):
    def test_fmt(self):
        self.assertEqual(fmt_srt(3910.2), "01:05:10,200")
        self.assertEqual(fmt_srt(0), "00:00:00,000")
        self.assertEqual(fmt_clock(3910.9), "1:05:10")


class TestPlan(unittest.TestCase):
    def test_3h(self):
        c = plan_chunks(3 * 3600, 30, 60)
        self.assertEqual(len(c), 6)
        self.assertEqual(c[1]["start"], 1800)
        self.assertEqual(c[0]["duration"], 1860)
        self.assertEqual(c[-1]["start"] + c[-1]["duration"], 10800)

    def test_no_tiny_tail(self):
        self.assertEqual(len(plan_chunks(1830, 30, 60)), 1)

    def test_short(self):
        self.assertEqual(plan_chunks(600, 30, 60), [{"index": 0, "start": 0.0, "duration": 600}])


class TestWav(unittest.TestCase):
    def test_slice_and_concat(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            make_wav(d / "full.wav", 10)
            slice_wav(d / "full.wav", d / "part.wav", 2.5, 3.0)
            with wave.open(str(d / "part.wav")) as r:
                self.assertEqual(r.getnframes(), 48000)
            m = build_speech_wav(d / "full.wav", d / "sp.wav", [(1.0, 2.0), (5.0, 5.5)], 0.5)
            self.assertEqual(m, [(0.0, 1.0, 1.0), (1.5, 2.0, 5.0)])
            with wave.open(str(d / "sp.wav")) as r:
                self.assertEqual(r.getnframes(), int(2.0 * 16000))


class TestRemap(unittest.TestCase):
    MAP = [(0.0, 4.2, 0.0), (4.7, 8.5, 19.64), (9.0, 12.0, 54.23)]

    def check(self, got, want):
        self.assertAlmostEqual(got[0], want[0], places=3)
        self.assertAlmostEqual(got[1], want[1], places=3)

    def test_map_word(self):
        self.check(map_word(1.0, 2.0, self.MAP), (1.0, 2.0))
        self.check(map_word(5.0, 5.5, self.MAP), (19.94, 20.44))
        self.check(map_word(4.0, 4.6, self.MAP), (4.0, 4.2))
        self.check(map_word(8.4, 9.4, self.MAP), (54.23, 54.63))
        self.check(map_word(4.3, 4.5, self.MAP), (19.64, 19.64))

    def test_parse_and_sentences(self):
        tok = lambda t, a, b, p: {"text": t, "offsets": {"from": a, "to": b}, "p": p}
        data = {"transcription": [{"tokens": [
            tok("[_BEG_]", 0, 0, 0.9), tok(" 해볼", 3000, 3500, 0.9), tok("게요", 3500, 3900, 0.9),
            tok(".", 3900, 4000, 0.9), tok(" 아", 4800, 5000, 0.8), tok(" 잡", 5000, 5300, 0.8),
            tok("았다", 5300, 5800, 0.6), tok("[_TT_300]", 5800, 5800, 0.5)]}]}
        words = parse_words(data)
        self.assertEqual([w["word"] for w in words], ["해볼게요.", "아", "잡았다"])
        words = remap_words(words, self.MAP)
        self.assertEqual(words[1]["start"], 19.74)
        sents = build_sentences(words, 0.8, 15)
        self.assertEqual([s["text"] for s in sents], ["해볼게요.", "아 잡았다"])
        self.assertEqual((sents[1]["start"], sents[1]["end"]), (19.74, 20.74))

    def test_dtw_times(self):
        tok = lambda t, d, p=0.9: {"text": t, "offsets": {"from": 2740, "to": 2740}, "p": p, "t_dtw": d}
        data = {"transcription": [{"offsets": {"from": 2590, "to": 3700}, "tokens": [
            tok("[_BEG_]", -1), tok(" 뒤에", 286), tok(" 조심", 316), tok("해", 340), tok(".", 364)]}]}
        words = parse_words(data)
        self.assertEqual([(w["word"], w["start"], w["end"]) for w in words],
                         [("뒤에", 2.86, 3.16), ("조심해.", 3.16, 3.7)])

    def test_monotonic(self):
        words = [{"start": 1.0, "end": 1.5, "word": "a", "prob": 1}, {"start": 0.5, "end": 0.8, "word": "b", "prob": 1}]
        out = remap_words(words, [(0.0, 10.0, 0.0)])
        self.assertEqual((out[1]["start"], out[1]["end"]), (1.0, 1.0))

    def test_split_by_gap_and_length(self):
        w = lambda s, e, t: {"start": s, "end": e, "word": t, "prob": 0.9}
        sents = build_sentences([w(0, 1, "a"), w(1.2, 2, "b"), w(3, 4, "c")], 0.8, 15)
        self.assertEqual([s["text"] for s in sents], ["a b", "c"])
        sents = build_sentences([w(i, i + 0.9, str(i)) for i in range(20)], 0.8, 5)
        self.assertTrue(all(s["end"] - s["start"] <= 5 for s in sents))


class TestBytes(unittest.TestCase):
    def test_split_hangul(self):
        b = "느낌".encode()
        raw = json.dumps({"transcription": [{"tokens": [
            {"text": "PLACEHOLDER1", "p": 0.9, "id": 1, "t_dtw": 10, "offsets": {"from": 0, "to": 100}},
            {"text": "PLACEHOLDER2", "p": 0.9, "id": 2, "t_dtw": 20, "offsets": {"from": 100, "to": 200}}],
            "offsets": {"from": 0, "to": 200}}]}).encode()
        raw = raw.replace(b"PLACEHOLDER1", b" " + b[:4]).replace(b"PLACEHOLDER2", b[4:])
        data = json.loads(raw.decode("utf-8", "surrogateescape"))
        self.assertEqual([w["word"] for w in parse_words(data)], ["느낌"])
        self.assertEqual(fix_bytes(b"\xec\x9d\xb4\xeb\x9d\xeb\x9d\xbc".decode("utf-8", "surrogateescape")), "이라")


class TestCombine(unittest.TestCase):
    def ws(self, text, prob, t0=0.0):
        return [{"start": t0 + i, "end": t0 + i + 0.5, "word": x, "prob": p}
                for i, (x, p) in enumerate(zip(text.split(), prob))]

    def test_pick_by_prob(self):
        from analyzer.combine import combine_words
        a = self.ws("하느라 근데 후문 열려 있긴 해요", [0.3, 0.9, 0.8, 0.9, 0.9, 0.9])
        b = self.ws("민수야 근데 홈은 열려 있긴 해요", [0.8, 0.9, 0.4, 0.9, 0.9, 0.9])
        out, st = combine_words(a, b)
        self.assertEqual(" ".join(w["word"] for w in out), "민수야 근데 후문 열려 있긴 해요")
        self.assertEqual([w["src"] for w in out][:3], ["second", "both", "base"])
        self.assertEqual(st["diff_spots"], 2)

    def test_insert_rules(self):
        from analyzer.combine import combine_words
        a = self.ws("아 그럼 가자", [0.9, 0.9, 0.9])
        b = self.ws("아 그럼 그럼 가자 진짜로", [0.9, 0.9, 0.95, 0.9, 0.5])
        out, _ = combine_words(a, b)
        self.assertEqual(" ".join(w["word"] for w in out), "아 그럼 가자")
        b2 = self.ws("아 그럼 빨리 가자", [0.9, 0.9, 0.95, 0.9])
        out2, _ = combine_words(a, b2)
        self.assertEqual(" ".join(w["word"] for w in out2), "아 그럼 빨리 가자")
        self.assertTrue(all(x["start"] <= y["start"] for x, y in zip(out2, out2[1:])))


class TestCombineGuards(unittest.TestCase):
    ws = TestCombine.ws

    def test_keep_base_when_second_misses(self):
        from analyzer.combine import combine_words
        a = self.ws("너무 숭한데 어 아니야 다리를 펴주시는 건가요 너무 웃겨", [0.9, 0.9] + [0.5] * 5 + [0.9, 0.9])
        b = self.ws("너무 숭한데", [0.9, 0.9]) + self.ws("이분", [0.8], 6.2) + self.ws("너무 웃겨", [0.9, 0.9], 7)
        out, _ = combine_words(a, b)
        text = " ".join(w["word"] for w in out)
        self.assertIn("다리를 펴주시는", text)
        self.assertIn("이분", text)

    def test_reject_repeated(self):
        from analyzer.combine import combine_words
        a = self.ws("후문으로 밖에 못 나와 왜냐니 대신에", [0.9] * 4 + [0.5, 0.9])
        b = self.ws("후문으로 밖에 못 나와 후문으로 밖에 못 나와 왜냐하니 대신에", [0.9] * 8 + [0.9, 0.9])
        out, _ = combine_words(a, b)
        self.assertEqual(" ".join(w["word"] for w in out), "후문으로 밖에 못 나와 왜냐니 대신에")


class TestLoop(unittest.TestCase):
    def mk(self, s, e, text):
        return {"start": s, "end": e, "text": text,
                "words": [{"start": s, "end": e, "word": x, "prob": 0.9} for x in text.split()]}

    def test_is_loop(self):
        self.assertTrue(is_loop(self.mk(0, 1, "아뇨" * 70)))
        self.assertTrue(is_loop(self.mk(0, 1, " ".join(["왔네"] * 10))))
        self.assertFalse(is_loop(self.mk(0, 1, "아니야 아니야 아니야 아니야")))
        self.assertFalse(is_loop(self.mk(0, 1, "하하하 너무 웃겨")))

    def test_spans(self):
        segs = [self.mk(0, 5, "안녕"), self.mk(10, 12, "아뇨" * 30), self.mk(40, 42, "다음 말")]
        self.assertEqual(loop_spans(segs, 60), [(5, 40)])
        self.assertEqual(loop_spans([self.mk(3, 4, "아뇨" * 30)], 60), [(0.0, 60)])


class TestSelect(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_track_list("1 5", 5), [1, 5])
        self.assertEqual(parse_track_list("5,1, 1", 5), [1, 5])
        self.assertEqual(parse_track_list("", 5), [])
        with self.assertRaises(ValueError):
            parse_track_list("6", 5)

    def test_recommend(self):
        tracks = [{"track": 1, "speech_ratio": 0.4}, {"track": 2, "speech_ratio": 0.5},
                  {"track": 5, "speech_ratio": 0.01}]
        self.assertEqual(recommend_exclude(tracks, 0.03), [5])


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.chunks = plan_chunks(3700, 30, 60)

    def test_owned(self):
        self.assertEqual(owned_range(self.chunks, 0, 60), (0.0, 1830.0))
        self.assertEqual(owned_range(self.chunks, 1, 60), (1830.0, 3630.0))
        self.assertEqual(owned_range(self.chunks, 2, 60)[1], math.inf)

    def test_offset_and_dedupe(self):
        results = [
            {"chunk_index": 0, "segments": [
                seg(10, 12, "안녕하세요"), seg(1815, 1818, "겹침 앞쪽 문장"),
                seg(1840, 1843, "겹침 뒤쪽 문장"), seg(1858, 1860, "잘린 문")]},
            {"chunk_index": 1, "segments": [
                seg(15, 18, "겹침 앞쪽 문장"), seg(40, 43, "겹침 뒤쪽 문장"), seg(100, 103, "아 잡았다 잡았다!")]},
            {"chunk_index": 2, "segments": [seg(50, 52, "마지막")]},
        ]
        merged, stats = merge_source(self.chunks, results, 60, FLT)
        self.assertEqual([s["text"] for s in merged],
                         ["안녕하세요", "겹침 앞쪽 문장", "겹침 뒤쪽 문장", "아 잡았다 잡았다!", "마지막"])
        self.assertEqual(merged[3]["start"], 1900)
        self.assertEqual(merged[4]["start"], 3650)
        self.assertEqual(stats, {"hallucination": 0, "repeat": 0, "collapsed": 0})

    def test_hallucination(self):
        self.assertTrue(is_hallucination(seg(0, 1, "  "), FLT))
        self.assertTrue(is_hallucination(seg(0, 1, "한글자막 by 한효정", p=0.75), FLT))
        self.assertTrue(is_hallucination(seg(0, 1, "시청해주셔서 감사합니다", p=0.2), FLT))
        self.assertFalse(is_hallucination(seg(0, 1, "시청해주셔서 감사합니다", p=0.9), FLT))
        self.assertFalse(is_hallucination(seg(0, 1, "자막 켜고 보세요"), FLT))

    def test_inner_repeats(self):
        w = lambda i, t: {"start": i, "end": i + 0.5, "word": t, "prob": 0.9}
        s = {"start": 0, "end": 30, "text": "", "words": [w(0, "잠깐만")] + [w(i, "우쭈쭈") for i in range(1, 26)] + [w(26, "오쮘쮘쮘쮘쮘쮘쮘!")]}
        self.assertTrue(collapse_repeats(s, 4))
        self.assertEqual(s["text"], "잠깐만 우쭈쭈 우쭈쭈 우쭈쭈 우쭈쭈 오쮘쮘쮘쮘!")
        s2 = {"start": 0, "end": 1, "text": "흐" + "허" * 200}
        collapse_repeats(s2, 4)
        self.assertEqual(s2["text"], "흐허허허허")
        s3 = {"start": 0, "end": 1, "text": "아뇨" * 70}
        collapse_repeats(s3, 4)
        self.assertEqual(s3["text"], "아뇨" * 4)
        ok = {"start": 0, "end": 1, "text": "아니야 아니야 아니야 아니야", "words": [w(i, "아니야") for i in range(4)]}
        self.assertFalse(collapse_repeats(ok, 4))

    def test_repeats(self):
        segs = [seg(-2, -1, "잡았다"), seg(-1, 0, "잡았다!")] + \
               [seg(i, i + 1, "중앙이 있는 걸 수도 있어.") for i in range(10)]
        kept, removed = drop_repeats(segs, 2)
        self.assertEqual([s["text"] for s in kept],
                         ["잡았다", "잡았다!", "중앙이 있는 걸 수도 있어.", "중앙이 있는 걸 수도 있어."])
        self.assertEqual(removed, 8)

class TestCloud(unittest.TestCase):
    def w(self, word, t, p=0.9):
        return {"start": t, "end": t + 0.4, "word": word, "prob": p}

    def test_parse_picks(self):
        from analyzer.cloudjudge import parse_picks
        self.assertEqual(parse_picks('```json\n{"1": "A", "2":"b", "3": "C"}```'), {1: "A", 2: "B"})
        self.assertEqual(parse_picks('{"1":"A","2":"B","3":'), {1: "A", 2: "B"})

    def test_agreed(self):
        from analyzer.cloudjudge import agreed
        self.assertEqual(agreed({1: "A", 2: "B", 3: "A"}, {1: "B", 2: "A", 3: "A"}, 4), {1: "a", 2: "b"})

    def test_rejudge(self):
        from analyzer.cloudjudge import make_judge, mark_spots
        from analyzer.combine import combine_words
        base = [self.w("민수야", 0), self.w("바다", 1, 0.95), self.w("놓을게", 2)]
        sec = [self.w("민수야", 0), self.w("갖다", 1, 0.5), self.w("놓을게", 2), self.w("진짜", 3, 0.95)]
        flow = mark_spots(base, sec)
        alts = [x for x in flow if "alt" in x]
        self.assertEqual([x["alt"] for x in alts], [("바다", "갖다"), ("", "진짜")])
        rule, _ = combine_words(base, sec)
        self.assertEqual([x["word"] for x in rule], ["민수야", "바다", "놓을게", "진짜"])
        log = []
        choice = {alts[0]["key"]: "b", alts[1]["key"]: "a"}
        out, st = combine_words(base, sec, judge=make_judge(choice, 0.9, log), judge_insert=True)
        self.assertEqual([x["word"] for x in out], ["민수야", "갖다", "놓을게"])
        self.assertEqual([(e["rule"], e["cloud"]) for e in log], [("a", "b"), ("b", "a")])

    def test_spacing_only_not_asked(self):
        from analyzer.cloudjudge import mark_spots
        base = [self.w("안되겠다", 0)]
        sec = [self.w("안", 0), self.w("되겠다.", 0.5)]
        self.assertFalse(any("alt" in x for x in mark_spots(base, sec)))

    def test_no_key_fallback(self):
        import analyzer.cloudjudge as cj
        old = cj.api_key
        cj.api_key = lambda *a, **k: None
        try:
            cfg = {"cloud_review": {"enabled": True}, "transcribe": {"split_gap": 0.8, "max_sentence_sec": 15}}
            choice, info = cj.review_track(cfg, [], Path(tempfile.gettempdir()), "t")
        finally:
            cj.api_key = old
        self.assertIsNone(choice)
        self.assertIn("API 키 없음", info["error"])

    def test_apply_fixes(self):
        from analyzer.cloudjudge import apply_fixes
        segs = [{"start": 0, "end": 2, "text": "철쑤 님 빨리", "words": [self.w("철쑤", 0), self.w("님", 0.5), self.w("빨리", 1)]}]
        applied, rejected = apply_fixes(segs, [{"line": 0, "from": "철쑤님", "to": "철수님"},
                                               {"line": 0, "from": "없는말", "to": "x"}])
        self.assertEqual(segs[0]["text"], "철수님 빨리")
        self.assertEqual((len(applied), len(rejected)), (1, 1))

    def test_fix_inside_word(self):
        from analyzer.cloudjudge import apply_fixes
        segs = [{"start": 0, "end": 2, "text": "비니티를 잘 만질", "words": [self.w("비니티를", 0), self.w("잘", 1), self.w("만질", 1.5)]}]
        applied, _ = apply_fixes(segs, [{"line": 0, "from": "비니티", "to": "유니티"}])
        self.assertEqual(segs[0]["text"], "유니티를 잘 만질")
        self.assertEqual(len(applied), 1)

class TestOverlap(unittest.TestCase):
    def w(self, word, t, p=0.9):
        return {"start": t, "end": t + 0.4, "word": word, "prob": p}

    def test_overlap_spot_and_apply(self):
        from analyzer.cloudjudge import add_overlap_spots, apply_overlap, mark_spots, overlap_spots
        from analyzer.combine import combine_words
        own_a = [{**self.w(x, t), "uid": ("a", k)} for k, (x, t) in enumerate([("아니야", 12), ("근데", 13), ("홈은", 14), ("무조건", 15), ("열려", 16)])]
        own_b = [{**self.w(x, t), "uid": ("b", k)} for k, (x, t) in enumerate([("아니야", 12), ("근데", 13), ("홈은", 14), ("무조건", 15), ("열려", 16)])]
        oth = [self.w(x, t) for x, t in [("아니야", 2), ("근데", 3), ("후문", 4), ("무조건", 5), ("열려", 6)]]
        sp = overlap_spots(own_a, own_b, 0, [(10, oth)], 11, 17)
        self.assertEqual([s["text"] for s in sp], [("홈은", "후문")])
        flow = add_overlap_spots(mark_spots(own_a, own_b), sp)
        alts = [x for x in flow if "alt" in x]
        self.assertEqual(len(alts), 1)
        words, _ = combine_words(own_a, own_b)
        log = []
        words = apply_overlap(words, sp, {alts[0]["key"]: "b"}, log)
        self.assertEqual([x["word"] for x in words], ["아니야", "근데", "후문", "무조건", "열려"])
        self.assertEqual(words[2]["start"], 14)
        self.assertEqual(len(log), 1)


class TestNames(unittest.TestCase):
    def test_replace(self):
        from analyzer.merge import apply_names
        segs = [{"text": "영휘님이잖아 영휘이 잡혔다", "words": [{"word": "영휘님이잖아"}, {"word": "영휘이"}, {"word": "잡혔다"}]}]
        n = apply_names(segs, {"영휘님": "영희님", "영휘이": "영희"})
        self.assertEqual(segs[0]["text"], "영희님이잖아 영희 잡혔다")
        self.assertEqual(n, 2)



class ModelsTest(unittest.TestCase):
    def test_dtw_for(self):
        from analyzer.models import dtw_for
        self.assertEqual(dtw_for("models/ggml-large-v3.bin"), "large.v3")
        self.assertEqual(dtw_for("ggml-large-v3-turbo.bin"), "large.v3.turbo")
        self.assertEqual(dtw_for("ggml-buzzasr-korean.bin"), "large.v3")
        self.assertEqual(dtw_for("ggml-komixv2-medium.bin"), "medium")
        self.assertEqual(dtw_for("ggml-mystery.bin"), "")

    def test_save_local_roundtrip(self):
        import tempfile, tomllib
        from analyzer.models import save_local
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "config.local.toml"
            f.write_text('[names]\nreplace = { "가" = "나" }\n', encoding="utf-8")
            save_local({"transcribe": {"second_model": "", "second_dtw": ""}}, f)
            save_local({"cloud_review": {"model": "claude-haiku-5-5"}}, f)
            data = tomllib.loads(f.read_text(encoding="utf-8"))
        self.assertEqual(data["names"]["replace"], {"가": "나"})
        self.assertEqual(data["transcribe"]["second_model"], "")
        self.assertEqual(data["cloud_review"]["model"], "claude-haiku-5-5")


class SceneTest(unittest.TestCase):
    def test_guess_roles(self):
        from analyzer.scene.signals import guess_roles
        info = {"selected": [2], "audio_tracks": [
            {"track": 1, "mean_db": -25.0, "speech_ratio": 0.3},
            {"track": 2, "mean_db": -28.0, "speech_ratio": 0.2},
            {"track": 3, "mean_db": -31.0, "speech_ratio": 0.0},
            {"track": 4, "mean_db": None, "speech_ratio": 0.0}]}
        self.assertEqual(guess_roles(info), {"1": "mixed", "2": "voice", "3": "game", "4": "silent"})

    def test_rel_z_spike(self):
        from analyzer.scene.windows import rel_z
        xs = [-30.0 + (i % 3) * 0.5 for i in range(100)]
        xs[50] = -10.0
        z = rel_z(xs)
        self.assertEqual(max(range(100), key=lambda i: z[i]), 50)
        self.assertEqual(z[10], 0.0 if xs[10] <= -29.5 else z[10])

    def test_pick_windows_no_overlap(self):
        from analyzer.scene.windows import pick_windows
        sc = [0.1] * 200
        for b in (20, 21, 22, 100, 150):
            sc[b] = 0.9
        wins = pick_windows(sc, bin_sec=5.0, top=10)
        self.assertEqual(len(wins), 3)
        spans = sorted((w["start"], w["end"]) for w in wins)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        self.assertTrue(all(w["end"] - w["start"] >= 15 for w in wins))


class SceneInferTest(unittest.TestCase):
    def test_frame_times_include_peak(self):
        from analyzer.scene.infer import frame_times
        ts = frame_times({"start": 100.0, "end": 220.0, "peaks": [187.5]})
        self.assertEqual(len(ts), 8)
        self.assertIn(187.5, ts)
        self.assertTrue(all(100 <= x <= 220 for x in ts))
        self.assertEqual(ts, sorted(ts))

    def test_clip_ranges_min_and_merge(self):
        from analyzer.scene.windows import clip_ranges
        wins = [{"start": 100.0, "end": 130.0, "peak_bin": 23, "score": 0.9},
                {"start": 160.0, "end": 190.0, "peak_bin": 35, "score": 0.8},
                {"start": 1000.0, "end": 1300.0, "peak_bin": 230, "score": 0.7},
                {"start": 10.0, "end": 30.0, "peak_bin": 3, "score": 0.6}]
        clips = clip_ranges(wins, 2000.0, top=4)
        self.assertTrue(all(c["end"] - c["start"] >= 120 for c in clips))
        spans = sorted((c["start"], c["end"]) for c in clips)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        first = [c for c in clips if c["rank_no"] == 1][0]
        self.assertEqual(sorted(first["ranks"]), [1, 2, 4] if first["start"] == 0 else [1, 2])
        self.assertEqual([c for c in clips if c["rank_no"] == 3][0]["end"], 1300.0)

    def test_transcript_part_marks_outside(self):
        from analyzer.scene.infer import transcript_part
        segs = [{"start": 80.0, "text": "앞", "speaker": "TRACK 2"},
                {"start": 110.0, "text": "안", "speaker": "TRACK 4"},
                {"start": 300.0, "text": "멀리", "speaker": "TRACK 2"}]
        lines = transcript_part(segs, {"start": 100.0, "end": 150.0}, ctx=30.0)
        self.assertEqual(len(lines), 2)
        self.assertIn("(클립 밖)", lines[0])
        self.assertNotIn("(클립 밖)", lines[1])

if __name__ == "__main__":
    unittest.main()
