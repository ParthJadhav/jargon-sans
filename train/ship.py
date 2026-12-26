"""Turn a trained network into the files the font is built from. usage: ship.py NET.pkl CHECKED [need]

data/net.npz       the network, in whole numbers
data/vocab.json    the spellings it knows
data/examples.tsv  messages it was not trained on, for the tests and the examples on the page
"""
import json, pickle, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build.lexicon import load
from build.net import Net
from build.vocab import Vocab

if __name__ == "__main__":
    groups, f, n = pickle.load(open(sys.argv[1], "rb"))
    if len(sys.argv) > 3: n["need"] = int(sys.argv[3])
    Vocab(groups).save(ROOT / "data/vocab.json"); Net(f, n).save(ROOT / "data/net.npz", [t.name for t in load()])
    ok = json.load(open(Path(sys.argv[2]) / "ok.json")); rows = [m for m in ok["new"] + ok["combo"] if zlib.crc32(m[0].lower().encode()) % 25 == 0]            # see SPARE in teach.py
    (ROOT / "data/examples.tsv").write_text("\n".join(f"{'; '.join(s[2] for s in spans)}\t{text}" for text, spans in rows) + "\n"); print(len(rows), "examples,", *(f"{x} {(ROOT / 'data' / x).stat().st_size // 1024} KB" for x in ("net.npz", "vocab.json", "examples.tsv")))
