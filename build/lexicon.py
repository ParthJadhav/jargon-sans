"""The dictionary: lexicon/<pack>.txt, one term per line."""
from dataclasses import dataclass
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKS = ["ui", "backend", "craft", "ai", "game", "data", "media"]
OF = re.compile(r"^(.+?) (of|to|as|in) ")          # "single point of failure": the head is "point"

def plural(n):
    if n.endswith("y") and n[-2] not in "aeiou": return n[:-1] + "ies"
    if n.endswith(("s", "x", "ch", "sh")): return n + "es"
    return n + "s"


@dataclass(frozen=True)
class Term:
    name: str
    kind: str      # n = countable, m = mass noun
    carrier: str   # sentence the term slots into
    meaning: str
    pack: str
    action: str = ""  # what "do this whole thing" becomes, if not verb + name

    @property
    def plural(self):
        n = self.name
        if self.kind == "m": return n
        of = OF.match(n)
        if of: return plural(of[1]) + n[of.end(1):]
        return plural(n)

    @property
    def verb(self):
        """What to do with it: "use memoization", "prevent SQL injection"."""
        verb = self.carrier.split(" ___")[0]
        return "build" if verb == "make" else verb

def load(packs=PACKS):
    terms = []; actions = dict(l.split(" | ") for l in (ROOT / "lexicon/actions.txt").read_text().splitlines() if l and l[0] != "#")
    for pack in packs:
        for line in (ROOT / f"lexicon/{pack}.txt").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                name, kind, carrier, meaning = (x.strip() for x in line.split(" | "))
                terms.append(Term(name, kind, carrier, meaning, pack, actions.pop(name, "")))
    assert len({t.name for t in terms}) == len(terms); assert not actions or packs != PACKS, f"no such term: {[*actions]}"
    return terms
