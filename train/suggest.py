"""Short lists of names for the labelling model. usage: suggest.py READER IN OUT [how many]    IN: one text per line, or a .json list of (text, spans)"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from train import reader

if __name__ == "__main__":
    m = reader.load(sys.argv[1]); src = Path(sys.argv[2]); k = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    rows = json.loads(src.read_text()) if src.suffix == ".json" else [(l.split("\t")[-1], []) for l in src.read_text().splitlines()]; rows = list({r[0]: r for r in rows}.values()); lists = reader.suggest(m, [r[0] for r in rows], k)
    with open(sys.argv[3], "w") as f:
        for (text, spans), names in zip(rows, lists): own = [s[2] for s in spans]; f.write(json.dumps({"text": text, "list": list(dict.fromkeys(own + names))[:max(k, len(own))]}) + "\n")
    print(len(rows), "lists")
