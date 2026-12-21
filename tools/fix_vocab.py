import struct, shutil, sys
sys.stdout.reconfigure(encoding="utf-8")
def layout(path):
    f = open(path, "rb"); f.read(4 + 44)
    n_mel, n_fft = struct.unpack("<2i", f.read(8)); f.seek(n_mel * n_fft * 4, 1)
    vstart = f.tell(); n, = struct.unpack("<i", f.read(4))
    for _ in range(n):
        l, = struct.unpack("<i", f.read(4)); f.seek(l, 1)
    return vstart, f.tell()
ref_vs, ref_ve = layout("models/ggml-large-v3.bin")
ref_vocab = open("models/ggml-large-v3.bin", "rb").read()[ref_vs:ref_ve] if False else None
with open("models/ggml-large-v3.bin", "rb") as f:
    f.seek(ref_vs); ref_vocab = f.read(ref_ve - ref_vs)
for src, dst in [("ggml-buzzasr-korean-f16.bin", "ggml-buzzasr-korean.bin"), ("ggml-medium-komixv2.bin", "ggml-komixv2-medium.bin")]:
    vs, ve = layout(f"models/{src}")
    with open(f"models/{src}", "rb") as i, open(f"models/{dst}", "wb") as o:
        o.write(i.read(vs)); o.write(ref_vocab); i.seek(ve); shutil.copyfileobj(i, o, 64 << 20)
    print(dst, "어휘", "%d→%d바이트" % (ve - vs, len(ref_vocab)))
