"""Why does a sentence become what it becomes? usage: python -m tools.explain "sentence" ...

Per word: the three counters (start, goes on, action; above zero means yes). Per description: the topics
that opened and the best terms with the points each word gave them.
"""
import sys

import numpy as np

from build.__main__ import model
from build.net import SURE, TOP, draw, reach


def explain(terms, vocab, net, text):
    toks = vocab.read(text); ids = [t[0] for t in toks]; z = net.counters(ids); n = net.n; print(f"\n{text}\n  -> {draw(net, vocab, terms, text)}")
    print("  " + "  ".join(f"{text[a:b]}{'*' if w == vocab.unknown else ''}:{s:+d}/{g:+d}/{k:+d}" for (w, a, b), (s, g, k) in zip(toks, z)))
    def run(weight, bias, more, words):
        s = np.clip(bias + more, 0, TOP)
        for w in words: s = np.clip(s + weight[w], 0, TOP)
        return s
    spans = [x for x in net.spans(ids) if x[0] < x[1]]
    for (a, b, do, sure), (x, y) in zip(spans, reach(ids, [q[:2] for q in spans])):
        words = ids[x:y + 1]; area, gate, score = run(n["wide"], n["wide_bias"], n["wide_sure"][sure], words), run(n["gate"], n["gate_bias"], n["gate_sure"][sure], words), run(n["weight"], n["bias"], n["sure"][sure], words)
        own = {t: c for c, ts in enumerate(n["topics"]) for t in ts}; home = {c: i for i, cs in enumerate(n["areas"]) for c in cs}; is_open = lambda c: area[home[c]] > n["wide_bar"] and gate[c] > n["bar"]
        print(f"  [{text[toks[a][1]:toks[b][2]]}]{' action' if do else ''}  sure {sure}/{len(SURE) - 1}  topics open {sum(map(is_open, home))}")
        for t in score.argsort()[::-1][:4]:
            print(f"     {score[t]:3d}{'' if is_open(own[t]) else ' closed'} {terms[t].name}: start {n['bias'][t] + n['sure'][sure]} " + " ".join(f"{text[toks[i][1]:toks[i][2]]}{n['weight'][ids[i], t]:+d}" for i in range(x, y + 1) if n["weight"][ids[i], t]))


if __name__ == "__main__":
    m = model()
    for s in sys.argv[1:]: explain(*m, s)
