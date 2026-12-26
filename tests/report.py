"""Measure a frozen font once on new requests. Usage: python -m tests.report g h

Only the aggregate scores are stored. Report the fraction of intended concepts
found and the fraction of suggestions accepted separately, since one request can
have several descriptions or an extra substitution.
"""
from collections import Counter
from hashlib import sha256
import json
import re
import sys

from tests import real
from tests.run import FONT, ROOT, reader, written


def measure(sets):
    font = reader()
    names = written(real.TERMS)
    results = {}
    for mode, flags in (("Fewer", {"ss15": True}), ("Balanced", {}), ("More", {"ss14": True})):
        def predict(text):
            shown = font.read(text, mark="\x01\x02", **flags)
            return [names[s] for s in re.findall("\x01([^\x02]*)\x02", shown.lower())]

        total = Counter()
        for name in sets:
            path = ROOT / "data/sealed" / (name + ".tsv")
            key = "../sealed/" + name if path.exists() else name
            counts = real.score(key, predict)
            total.update(counts)
            print(mode, name, real.line(counts))
        results[mode] = dict(total)
    return {"font_sha256": sha256(FONT.read_bytes()).hexdigest(), "sets": sets, "scores": results}


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit(__doc__)
    report = measure(sys.argv[1:])
    out = ROOT / "dist/accuracy.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["scores"], indent=2))
