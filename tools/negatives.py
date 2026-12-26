"""Ordinary English, to learn silence from and to count false alarms on."""
import random, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

def sentences(name, limit=None, seed=0):
    out = []
    for line in (ROOT / f"data/negative/{name}.txt").read_text().splitlines():
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if 3 <= len(s.split()) <= 60]
    random.Random(seed).shuffle(out)
    return out[:limit]

def held(name):
    """An eighth of the text is never used for learning, only for counting false alarms."""
    s = sentences(name, None, 1); return s[:len(s) // 8]

def training(name):
    s = sentences(name, None, 1); return s[len(s) // 8:]
