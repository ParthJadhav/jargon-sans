"""The terms by number, in the order of the lexicon."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build.lexicon import load

NAMES = [t.name for t in load()]; INDEX = {n: i for i, n in enumerate(NAMES)}
CHAT = ROOT / "data/chat.txt"                 # real chat messages, see chat.py; the first 4,000 are only for counting false changes


def chat():
    if not CHAT.exists(): sys.exit("data/chat.txt is missing: run train/chat.py first")
    return CHAT.read_text().splitlines()
