"""Messages for training: read, cut into words, glued together the way people string wishes together."""
import glob, json, random, re, sys
from pathlib import Path

from build import corpus
from build.vocab import STOP, WORD, ends, fold
from tools import negatives
from train.data import INDEX, ROOT, chat

OUT, THING, ACTION, ON = range(4)              # not in a description; a thing starts; an action starts; goes on
GLUE = [". ", ". ", ", ", " and ", " and also ", ". also ", " ", ", then ", ". and ", " but ", "? ", "! ", "; ", " plus ", "\n"]
MARKS = re.compile(r"<([^<>/][^<>]*)>(.+?)</\1>")
A_THING = re.compile(r"(?:an?|the|some|those|these|one|two|three|my|that|this|little|small|big|tiny)\b", re.I)


def words(text):
    """The tokens of Vocab.read(), as words. The sign at the end of a sentence has a space behind it."""
    return [(m.group() + " " * ends(text, m), m.start(), m.end()) for m in WORD.finditer(fold(text)) if m.group()[0].isalnum() or m.group() in STOP]


def tagged(text, spans=()):
    """spans: [(from, to, term, N, V or None for unknown)] -> words, their tags, and for the words of a description which of the spans."""
    w = words(text); tag, src = [OUT] * len(w), [-1] * len(w)
    for k, (a, b, _, kind) in enumerate(spans):
        cover = [i for i, x in enumerate(w) if x[1] >= a and x[2] <= b and x[0].strip() not in STOP]
        if cover and src[cover[0]] < 0:
            i, j = cover[0], cover[-1]; tag[i:j + 1] = [ACTION if kind == "V" else THING] + [ON] * (j - i); src[i:j + 1] = [k] * (j - i + 1)
    return [x[0] for x in w], tag, src


def combos(path):
    """Messages with <term>words</term> around several descriptions -> [(text, spans)]"""
    out = []
    for line in Path(path).read_text().splitlines():
        text = line.partition("\t")[2]; clean, spans, at, bad = "", [], 0, False
        for m in MARKS.finditer(text):
            clean += text[at:m.start()]; term, inner = m[1], m[2].strip(); at = m.end()
            bad |= term not in INDEX or len(inner.split()) < 2; spans.append((len(clean), len(clean) + len(inner), term, "N" if A_THING.match(inner) else "V")); clean += inner
        clean += text[at:]
        if spans and not bad and not re.search(r"[<>\[\]{}]", clean) and not any(corpus.close(s[2], clean) for s in spans): out.append((clean, spans))
    return out


def labelled(path):
    """What tools/label.py found -> [(text, spans, all of them sure?)]"""
    out = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line); text, spans, sure = r["text"], [], True
        for said, term, certain in sorted(r["says"], key=lambda x: -len(x[0])):
            a = text.find(said); b = a + len(said)
            if term not in INDEX or a < 0 or len(said.split()) < 2 or corpus.close(term, text): continue
            if any(a < y and b > x for x, y, *_ in spans): continue                          # the longer description wins
            spans.append((a, b, term, "N" if A_THING.match(said) else "V")); sure &= certain
        out.append((text, sorted(spans), sure))
    return out


def marked(kind):
    """Messages written for one term -> [(text, spans)]. kind: "gemma", whole messages, or "ways", many short descriptions of the same term."""
    return [(t, [(a, b, term, kind)]) for term, t, a, b, kind in corpus.read(sorted(glob.glob(str(ROOT / f"data/written/{kind}*.tsv"))))]


def plain():
    """Ordinary text: real chat, ready-made prompts, prose, and messages written to be ordinary."""
    ok = lambda l: 3 <= len(l.split()) <= 60 and "[[" not in l and "{{" not in l
    said = [l.partition("\t")[2] for f in sorted(glob.glob(str(ROOT / "data/written/*plain*.tsv"))) for l in Path(f).read_text().splitlines()]
    return [l for l in chat()[4000:] if ok(l)], *([l for n in ns for l in negatives.training(n) if ok(l)] for ns in (("prompts",), ("web", "brown"))), [l for l in dict.fromkeys(said) if ok(l)]


class Mixer:
    """pools: [(share, [(text, spans)])]. Gives words, tags and the number of the description each word belongs to; self.label: number -> term."""

    def __init__(self, pools, seed=0, more=.42):
        self.rnd = random.Random(seed); self.pools, self.label, self.more = [], [], more; self.glue = [tagged(g) for g in GLUE]; self.share = [s for s, _ in pools]
        for _, messages in pools:
            pool = []
            for text, spans in messages:
                w, tag, src = tagged(text, spans); pool.append((tuple(map(sys.intern, w)), bytes(tag), bytes(s + 1 for s in src), len(self.label))); self.label += [INDEX[s[2]] for s in spans]        # small: there are many
            self.pools.append(pool)
        self.left = [[] for _ in self.pools]

    def pick(self):
        """Every message of a pool has its turn before one comes again."""
        k = self.rnd.choices(range(len(self.pools)), self.share)[0]
        if not self.left[k]: self.left[k] = self.rnd.sample(range(len(self.pools[k])), len(self.pools[k]))
        w, tag, src, base = self.pools[k][self.left[k].pop()]; return list(w), list(tag), [base + s - 1 if s else -1 for s in src]

    def one(self, longest=90):
        out = list(self.pick())
        while self.rnd.random() < self.more and len(out[0]) < longest:
            for part in (self.rnd.choice(self.glue), self.pick()):
                for x, y in zip(out, part): x += y
        if self.rnd.random() < .3:                     # Chrome reads the lines of a paragraph on their own, so a text may begin anywhere but inside a description
            src = out[2]; at = [i for i in range(len(src)) if src[i] >= 0 and (i == 0 or src[i - 1] != src[i])]; free = [i for i in range(len(src)) if src[i] < 0]
            cut = self.rnd.choice(at) if at and (not free or self.rnd.random() < .6) else self.rnd.choice(free); out = [x[cut:] for x in out]
        return [x[:longest] for x in out]
