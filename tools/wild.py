"""Print sentences as the font draws them, terms in [brackets]. usage: python -m tools.wild < sentences.txt"""
import sys
from tests.run import reader
R = reader()
for s in map(str.strip, sys.stdin):
    if s and s[0] != "#":
        got = R.read(s); print(s if got != s else f"--- {s}"); got != s and print("      ", got)
