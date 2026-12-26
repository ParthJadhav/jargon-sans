"""Which terms are easy to mix up? -> data/near.json, so that tools/write.py can steer clear of the neighbours. usage: near.py"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from sentence_transformers import SentenceTransformer

from build.lexicon import load

if __name__ == "__main__":
    terms = load(); e = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode([f"{t.name}: {t.meaning}" for t in terms], normalize_embeddings=True); s = e @ e.T; out = {}
    for i, t in enumerate(terms): s[i, i] = -1; out[t.name] = [terms[j].name for j in (-s[i]).argsort()[:3] if s[i, j] > .42]
    (ROOT / "data/near.json").write_text(json.dumps(out, indent=0))
