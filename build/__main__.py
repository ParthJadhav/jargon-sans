"""Build the fonts: lexicon/ + data/vocab.json + data/net.npz -> dist/. usage: python -m build"""
import json, os, time
from pathlib import Path

from fontTools.ttLib import TTFont

from .compiler import Compiler
from .lexicon import load
from .net import Net
from .vocab import Vocab

ROOT = Path(os.environ.get("JARGON", Path(__file__).resolve().parent.parent)); DIST = ROOT / "dist"        # JARGON: another copy of the files, for experiments
FAMILY = "Jargon Sans"


def model():
    """(terms, vocabulary, network) as they ship."""
    terms, vocab = load(), Vocab.load(ROOT / "data/vocab.json"); return terms, vocab, Net.load(ROOT / "data/net.npz", [t.name for t in terms], vocab)


def main():
    start = time.time(); say = lambda *a: print(f"{time.time() - start:5.1f}s", *a, flush=True)
    terms, vocab, net = model()
    args = (ROOT / "sources/Geist-Variable.ttf", vocab, net, terms, FAMILY)
    DIST.mkdir(exist_ok=True)
    reader = Compiler(*args)
    reader.compile(notes=False)
    reader.save(DIST / "reader.ttf")
    order = reader.base_order + reader.new
    del reader
    c = Compiler(*args)
    c.compile()
    assert order == c.base_order + c.new
    say(len(c.lookups), "lookups")
    ttf = DIST / "JargonSans-Variable.ttf"; c.save(ttf); say(ttf.name, ttf.stat().st_size // 1024, "KB")
    (DIST / "glyphs.json").write_text(json.dumps(c.base_order + c.new))
    (DIST / "terms.json").write_text(json.dumps([{"name": t.name, "meaning": t.meaning, "pack": t.pack} for t in terms], indent=0))
    f = TTFont(ttf, lazy=True, recalcTimestamp=False); f.flavor = "woff2"; web = ttf.with_suffix(".woff2"); f.save(web); say(web.name, web.stat().st_size // 1024, "KB")


if __name__ == "__main__": main()
