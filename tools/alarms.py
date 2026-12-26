"""What the font changes in ordinary text it never saw. usage: python -m tools.alarms [prompts|web|brown] [how many to show]"""
import random, sys
from collections import Counter

from tests.run import reader, spans, written
from tests import real
from tools.negatives import held

if __name__ == "__main__":
    R, names = reader(), written(real.TERMS); text = held(sys.argv[1] if len(sys.argv) > 1 else "prompts"); found = [(s, R.read(s)) for s in text]; found = [(s, g) for s, g in found if "[" in g and "[" not in s]
    words = sum(len(s.split()) for s in text); n = sum(len(spans(g)) for _, g in found); print(f"{n} in {words} words = {n / words * 1000:.2f} per 1,000", Counter(names[x] for _, g in found for x in spans(g.lower())).most_common(20))
    for s, g in random.Random(5).sample(found, min(len(found), int(sys.argv[2]) if len(sys.argv) > 2 else 30)): print("  ", s[:160]); print("     ", g[:160])
