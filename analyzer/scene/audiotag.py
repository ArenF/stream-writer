import array
import ctypes
import wave
from pathlib import Path

from ..common import resolve


class _Tag(ctypes.Structure):
    _fields_ = [("index", ctypes.c_int), ("score", ctypes.c_float), ("label", ctypes.c_char_p)]


class Ced:
    def __init__(self, dll, model):
        dll, model = resolve(dll), resolve(model)
        if not dll.exists():
            raise SystemExit(f"ced.dll이 없어요: {dll} (README의 '설치' 참고)")
        if not model.exists():
            raise SystemExit(f"소리 분류 모델이 없어요: {model}")
        self.lib = lib = ctypes.CDLL(str(dll))
        lib.ced_capi_load.restype = ctypes.c_void_p
        lib.ced_capi_load.argtypes = [ctypes.c_char_p]
        lib.ced_capi_free.argtypes = [ctypes.c_void_p]
        lib.ced_capi_last_error.restype = ctypes.c_char_p
        lib.ced_capi_last_error.argtypes = [ctypes.c_void_p]
        lib.ced_capi_num_classes.argtypes = [ctypes.c_void_p]
        lib.ced_capi_label.restype = ctypes.c_char_p
        lib.ced_capi_label.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.ced_capi_classify_pcm.restype = ctypes.c_int
        lib.ced_capi_classify_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                              ctypes.c_int, ctypes.POINTER(_Tag), ctypes.c_int]
        self.ctx = lib.ced_capi_load(str(model).encode("utf-8"))
        if not self.ctx:
            raise SystemExit(f"소리 분류 모델을 못 읽었어요: {lib.ced_capi_last_error(None).decode(errors='replace')}")
        self.n = lib.ced_capi_num_classes(self.ctx)
        self.labels = [lib.ced_capi_label(self.ctx, i).decode("utf-8") for i in range(self.n)]
        self._out = (_Tag * self.n)()

    def probs(self, samples, sr=16000):
        buf = (ctypes.c_float * len(samples)).from_buffer(samples)
        k = self.lib.ced_capi_classify_pcm(self.ctx, buf, len(samples), sr, self._out, self.n)
        if k < 0:
            raise RuntimeError(self.lib.ced_capi_last_error(self.ctx).decode(errors="replace"))
        p = [0.0] * self.n
        for t in self._out[:k]:
            p[t.index] = t.score
        return p

    def close(self):
        if self.ctx:
            self.lib.ced_capi_free(self.ctx)
            self.ctx = None


def read_wav_f32(path, start=0.0, dur=None):
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if sw != 2:
            raise ValueError("16비트 WAV만 지원해요")
        w.setpos(min(int(start * sr), w.getnframes()))
        n = w.getnframes() - w.tell() if dur is None else int(dur * sr)
        raw = array.array("h", w.readframes(n))
    if ch > 1:
        raw = array.array("h", (sum(raw[i:i + ch]) // ch for i in range(0, len(raw), ch)))
    return array.array("f", (x / 32768.0 for x in raw)), sr
