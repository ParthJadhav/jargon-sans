"""Which spellings the font knows, and which of them it treats as the same word.

A token is a group of spellings. Group 0 is padding, 1 an unknown word, 2 a comma or other sign
between words, 3 the end of a sentence, 4 a number.
"""
import json, re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

STOP = set(".,;:!?()[]{}/\\|<>`@#=*_\"\u2014\u2013\u2026\u201c\u201d\u2022&+~%$^")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*|[^\sa-z0-9]")
ENDS = set(".?!")                # with a space or nothing behind them
SPECIAL = ["<pad>", "<unknown>", "<stop>", "<end>", "<number>"]


def fold(text):
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def ends(text, sign):
    """Does this sign end a sentence? "v1.5" does not."""
    return sign.group() in ENDS and text[sign.end():sign.end() + 1] in ("", " ", "\n", "\t")


@lru_cache(None)
def lemma(word):
    import simplemma
    return simplemma.lemmatize(word, lang="en").lower()


class Vocab:
    pad, unknown, stop, end, number = range(5)

    def __init__(self, groups):
        """groups: [[spelling, ...], ...], the first five are SPECIAL."""
        self.groups = groups; self.names = [g[0] for g in groups]
        self.index = {w: i for i, g in enumerate(groups) for w in g}

    def __len__(self): return len(self.groups)

    def look(self, word):
        """The longest known word this one starts with, if it is all of it or an apostrophe follows."""
        if word[0].isdigit(): return self.number
        head = next((word[:n] for n in range(len(word), 0, -1) if word[:n] in self.index), None)
        return self.index[head] if head and (head == word or word[len(head)] == "'") else self.unknown

    def read(self, text):
        """[(token, start, end)]"""
        out = []
        for m in WORD.finditer(fold(text)):
            w = m.group()
            if w[0].isalnum(): out.append((self.look(w), m.start(), m.end()))
            elif w in STOP: out.append((self.end if ends(text, m) else self.stop, m.start(), m.end()))
        return out

    def save(self, path):
        Path(path).write_text("[\n" + ",\n".join(json.dumps(g) for g in self.groups) + "\n]\n")

    @classmethod
    def load(cls, path): return cls(json.loads(Path(path).read_text()))

    @classmethod
    def build(cls, texts, ordinary=(), least=4, merge=12, common=6, typo=2, slip=600):
        """texts: what the network learns from; every word seen `least` times. Spellings of one lemma share a token when they are
        too rare to learn on their own. ordinary: other English text; its common words are worth knowing too, because a language
        model knows what they mean, and its frequent typos join the word that was meant. So do swapped letters in the `slip` most used
        words ("poeple") and words without their apostrophe ("theyre")."""
        def count(ts):
            seen = Counter()
            for t in ts: seen.update(w for w in WORD.findall(fold(t)) if re.fullmatch(r"[a-z][a-z0-9']*", w) and len(w) < 22)
            return seen
        seen, wide = count(texts), count(ordinary); words = {w for w, n in seen.items() if n >= least}; words |= {w for w, n in wide.items() if n >= common and w.isalpha()}
        both = seen + wide; meant = {}
        for w, n in both.items():
            if w in words or n < typo or len(w) < 5 or not w.isalpha(): continue
            near = max((x for x in slips(w) if x in words), key=lambda x: both[x], default=None)
            if near and both[near] >= 40 * n: meant[w] = near
        for w in words:
            if "'" in w and w.replace("'", "") not in words: meant[w.replace("'", "")] = w
        for w in sorted((w for w in seen if w in words and len(w) > 3 and w.isalpha()), key=lambda w: -seen[w])[:slip]:
            for i in range(len(w) - 1):
                x = w[:i] + w[i + 1] + w[i] + w[i + 2:]
                if 40 * both[x] < both[w] and x not in words and x not in meant: meant[x] = w
        groups = defaultdict(list)
        for w in sorted(words, key=lambda w: (-both[w], w)): groups[lemma(w) if seen[w] < merge else w].append(w)
        home = {w: g for g in groups.values() for w in g}
        for w, x in sorted(meant.items()): home[x].append(w)
        return cls([[s] for s in SPECIAL] + [g for _, g in sorted(groups.items())])


def slips(w):
    """Every word one slip away: a letter swapped with its neighbour, missing, doubled, wrong or too many."""
    abc = "abcdefghijklmnopqrstuvwxyz"; out = set()
    for i in range(len(w) + 1):
        a, b = w[:i], w[i:]
        if len(b) > 1: out.add(a + b[1] + b[0] + b[2:])
        if b: out.add(a + b[1:]); out.update(a + c + b[1:] for c in abc)
        out.update(a + c + b for c in abc)
    return out - {w}

