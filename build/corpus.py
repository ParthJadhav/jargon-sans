"""Training messages with the describing words marked: [[a thing]] or {{an action}}."""
import re
from pathlib import Path

from .lexicon import load

ROOT = Path(__file__).resolve().parent.parent
MARK = re.compile(r"\[\[(.+?)(?:\]\]|\}\})|\{\{(.+?)(?:\}\}|\]\])")


def said(line):
    """'term<TAB>text with one marked part' -> (term, text, start, end, kind) or None. Offsets are characters."""
    term, _, text = line.partition("\t")
    found = list(MARK.finditer(text))
    if len(found) != 1: return None
    m = found[0]; inner = (m[1] or m[2]).strip(); kind = "N" if m[1] else "V"
    before, after = text[:m.start()], text[m.end():]
    if re.search(r"[\[\]{}]", before + inner + after) or len(inner.split()) < 2: return None
    if not re.fullmatch(r"[\x00-\x7f\u2018-\u2026]*", text): return None
    return term, before + inner + after, len(before), len(before) + len(inner), kind


def close(term, text):
    """Does the message give the name away?"""
    t, x = re.sub(r"[^a-z0-9]", "", term.lower()), re.sub(r"[^a-z0-9]", "", text.lower())
    return t in x


def read(paths):
    names = {t.name for t in load()}; out, seen = [], set()
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = said(line)
            if not r or r[0] not in names or close(r[0], r[1]): continue
            key = (r[0], re.sub(r"\W+", " ", r[1].lower()))
            if key in seen: continue
            seen.add(key); out.append(r)
    return out
