"""How much of what people really type does the reader catch? usage: real.py [files...]

data/real/*.tsv: request, the same request with the terms in it, the terms ("-" for an ordinary request).
"""
import re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build.lexicon import load

TERMS = load(); norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
ALIAS = {}
for line in (ROOT / "data/real/alias.tsv").read_text().splitlines(): a, _, b = line.partition("\t"); ALIAS[norm(a)] = b.split("; ")


def known(term):
    """The names the font has for a term, perhaps none. "a / b": either is right."""
    if " / " in term: return [x for part in term.split(" / ") for x in known(part)]
    if norm(term) in ALIAS: return ALIAS[norm(term)]
    n = norm(term); same = {n, n.removesuffix("s"), n.removesuffix("es"), n.removesuffix("ing"), n.removesuffix("ing") + "e", n + "s"}
    return [t.name for t in TERMS if norm(t.name) in same or norm(t.plural) in same][:1]


def rows(name):
    for line in (ROOT / f"data/real/{name}.tsv").read_text().splitlines():
        said, want, terms = line.split("\t"); yield said, want, [known(t) for t in terms.split("; ") if t.strip() != "-"], terms


def score(name, read, show=0):
    """read(text) -> names of the terms shown."""
    c, misses, wrongs = Counter(), [], []
    for said, _, want, terms in rows(name):
        got = read(said); c["requests"] += 1
        if not want: c["plain"] += 1; c["plain changed"] += bool(got); wrongs += [(g, "-", said) for g in got]; continue
        have = [w for w in want if w]; c["concepts"] += len(want); c["in font"] += len(have); left = list(got)
        for w in have:
            hit = next((g for g in left if g in w), None)
            if hit: left.remove(hit); c["caught"] += 1
            else: misses.append((w[0], got, said))
        c["wrong term"] += len(left); wrongs += [(g, terms, said) for g in left]
    if show:
        print("  MISSED"); [print("    ", *m) for m in misses[:show]]; print("  WRONG"); [print("    ", *m) for m in wrongs[:show]]
    return c


def line(c): return f"caught {c['caught']}/{c['in font']} in the font ({c['caught'] / max(1, c['in font']):.0%}), {c['caught'] / max(1, c['concepts']):.0%} of all {c['concepts']}; wrong terms {c['wrong term']}; plain requests changed {c['plain changed']}/{c['plain']}"
