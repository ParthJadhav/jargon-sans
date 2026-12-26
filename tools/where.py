"""Where shaping time goes: run calt cut off after N lookups. usage: where.py <font.ttf>"""
import struct, sys, time; sys.path.insert(0, ".")
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from tools import negatives
raw = bytearray(open(sys.argv[1], "rb").read()); f = TTFont(sys.argv[1], lazy=True); base = f.reader.tables["GSUB"].offset
feats = base + struct.unpack_from(">H", raw, base + 6)[0]; n = struct.unpack_from(">H", raw, feats)[0]
at = {feats + struct.unpack_from(">H", raw, feats + 6 + 6 * i)[0] for i in range(n) if raw[feats + 2 + 6 * i:feats + 6 + 6 * i] == b"calt"}
total = max(struct.unpack_from(">H", raw, a + 2)[0] for a in at); a = [a for a in at if struct.unpack_from(">H", raw, a + 2)[0] == total][0]
text = " ".join(" ".join(negatives.sentences("prompts", 3000, 3)).split()[:900]); prev = 0
face0 = hb.Face(hb.Blob.from_file_path(sys.argv[1]))
index = struct.unpack_from(f">{total}H", raw, a + 4); lk = base + struct.unpack_from(">H", raw, base + 8)[0]
def kind(i):
    o = lk + struct.unpack_from(">H", raw, lk + 2 + 2 * i)[0]; c = struct.unpack_from(">H", raw, o + 4)[0]; e = o + struct.unpack_from(">H", raw, o + 6)[0]
    return f"type {struct.unpack_from('>H', raw, e + 2)[0]} x{c}"
marks = sorted({1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 100, 200, 300, 400, 600, 800} | set(range(total - 26, total + 1)))
def cost(k):
    struct.pack_into(">H", raw, a + 2, k); font = hb.Font(hb.Face(bytes(raw))); best = 9
    for _ in range(4):
        b = hb.Buffer(); b.add_str(text); b.guess_segment_properties(); t = time.perf_counter(); hb.shape(font, b); best = min(best, time.perf_counter() - t)
    return best * 1000
rows = [(k, cost(k)) for k in marks if 0 < k <= total]
for k, c in rows:
    if c - prev > .4 or k == total: print(f"after {k:5d}/{total}  {c:6.1f} ms  +{c - prev:5.1f}  ({kind(index[k - 1])})")
    prev = c
