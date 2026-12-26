"""Train the reader on everything that has been checked, and let it read the texts the small network learns from.

usage: teach.py CHECKED READER.pt [base] [steps] [size] [lr]          CHECKED: folder from check.py, with labelled*.json from tools/label.py
       teach.py CHECKED READER.pt samples SAMPLES.pt [how many]"""
import glob, json, sys, time, zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from train import mixer, reader

T = lambda texts: [(t, ()) for t in texts]
SPARE = 25                       # one message in this many is kept for testing
spare = lambda m: zlib.crc32(m[0].lower().encode()) % SPARE == 0


def pools(folder, held=False, mine=None):
    """[(share, messages)] for the reader or, with what the reader found itself, for the small network."""
    ok = json.load(open(Path(folder) / "ok.json")); wild, prompts, prose, said = mixer.plain(); seen = {}
    for f in sorted(glob.glob(str(Path(folder) / "labelled*.json"))):
        for text, spans, sure in mixer.labelled(f):
            if sure: seen[text] = spans
    seen = dict(mine or ()) | seen; some = [(t, s) for t, s in seen.items() if s]; none = [(t, ()) for t, s in seen.items() if not s]
    wild = [t for t in wild if t not in seen]; shares = (.23, .15, .18, .16, .13, .06, .01, .02, .06) if mine is None else (.27, .19, .14, .11, .10, .07, .05, .03, .04)      # the small network needs more ordinary text to learn restraint
    out = zip(shares, (ok["new"], ok["ways"], ok["combo"], some, none, T(wild), T(prompts), T(prose), T(said)))
    return [(s, p) for s, p in ((s, [m for m in p if spare(m) == held]) for s, p in out) if p]


def guessed(m, seen, sure=.45):
    """What the reader itself finds in messages nobody has labelled: [(text, spans)], without the ones it is unsure about."""
    texts = [t for t in dict.fromkeys(l.partition("\t")[2] for f in sorted(glob.glob(str(ROOT / "data/written/open*.tsv"))) for l in Path(f).read_text().splitlines()) if t not in seen and len(t.split()) > 2]; out = []
    for t, (w, spans) in zip(texts, reader.read(m, texts)):
        best = [q.max(0) for *_, q in spans]
        if all(b.values > sure for b in best): out.append((t, [(w[a][1], w[b][2], reader.NAMES[int(x.indices)], "V" if do else "N") for (a, b, do, *_), x in zip(spans, best) if x.indices < reader.N]))
    print(f"{len(out)} of {len(texts)} unlabelled messages read, {sum(len(s) for _, s in out)} descriptions", flush=True); return out


def main():
    t0 = time.time(); show = lambda parts: print(*(f"{s:.0%} of {len(p)}" for s, p in parts), flush=True); parts = pools(sys.argv[1])
    if len(sys.argv) > 3 and sys.argv[3] == "samples":
        m = reader.load(sys.argv[2]); parts = pools(sys.argv[1], mine=guessed(m, {t for _, p in parts for t, _ in p})); show(parts); many = int(sys.argv[5]) if len(sys.argv) > 5 else 400000; marked = [p for _, p in parts]
        torch.save(dict(train=reader.samples(m, mixer.Mixer(parts), many), held=reader.samples(m, mixer.Mixer(pools(sys.argv[1], True), seed=5), 12000), texts=[t for p in marked for t, s in p if s], ordinary=[t for p in marked for t, s in p if not s]), sys.argv[4]); print(f"{many} samples read, {time.time() - t0:.0f}s"); return
    show(parts); mix = mixer.Mixer(parts)
    base, steps, size, lr = (sys.argv[3:] + ["BAAI/bge-base-en-v1.5", "10000", "32", "4e-5"][len(sys.argv) - 3:])[:4]
    m = reader.fit(reader.Reader(base).cuda(), mix, mix.label, int(steps), size=int(size), lr=float(lr), test=reader.exam); torch.save({"base": base, "state": m.state_dict()}, sys.argv[2])


if __name__ == "__main__": main()
