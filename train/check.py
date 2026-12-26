"""Do the written messages really describe the terms they were written for?

usage: check.py OUT [steps]                          the first messages
       check.py OUT with READER.pt KIND FILE...      more messages of a kind (new, ways or combo), judged by readers that have never seen them

A reader is trained on one half of the messages and judges the other half, and the other way round. OUT gets the messages it agrees with
(ok.json) and those it does not (doubt.json, with a short list of names for tools/label.py)."""
import glob, json, random, sys, time, zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build import corpus
from train import mixer, reader
from train.data import INDEX, NAMES

BASE = "BAAI/bge-base-en-v1.5"
T = lambda texts: [(t, ()) for t in texts]


@torch.no_grad()
def believes(m, messages, size=192):
    """For every message, for every marked part: how likely is the term it is marked with, and is it the first guess?"""
    order = sorted(range(len(messages)), key=lambda i: len(messages[i][0])); out = [None] * len(messages)
    for z in range(0, len(order), size):
        part = order[z:z + size]; t = [mixer.tagged(*messages[i]) for i in part]; _, h = m.see([x[0] for x in t]); spans, who = [], []
        for r, (i, (w, tag, src)) in enumerate(zip(part, t)):
            for a, b, k in reader.described(tag, src): spans.append((r, a, b)); who.append((i, INDEX[messages[i][1][k][2]]))
            out[i] = []
        p = m.call(h, spans).float(); y = torch.tensor([t for _, t in who]).cuda(); q = p[torch.arange(len(y)), y].cpu(); top = p.argmax(-1).eq(y).cpu()
        for (i, _), x, first in zip(who, q.tolist(), top.tolist()): out[i].append((x, first))
    return out


good = lambda b: bool(b) and all(first or x > .25 for x, first in b)


def more(out, readers, kind, files):
    """Add the messages that readers trained on others agree with."""
    ok = json.load(open(out / "ok.json")); seen = {m[0].lower() for ms in ok.values() for m in ms}; new = []
    found = [m for f in files for m in mixer.combos(f)] if kind == "combo" else [(t, [(a, b, term, do)]) for term, t, a, b, do in corpus.read(files)]
    for t, spans in found:
        if t.lower() not in seen: seen.add(t.lower()); new.append((t, spans))
    judged = believes(reader.load(readers), new); keep = [m for m, b in zip(new, judged) if good(b)]; ok[kind] += keep; json.dump(ok, open(out / "ok.json", "w")); print(kind, f"{len(keep)} of {len(new)} agreed, {len(ok[kind])} in all", flush=True)


def main():
    if sys.argv[2:3] == ["with"]: return more(Path(sys.argv[1]), sys.argv[3], sys.argv[4], sys.argv[5:])
    t0 = time.time(); out = Path(sys.argv[1]); out.mkdir(exist_ok=True); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    new, ways = mixer.marked("gemma"), mixer.marked("ways"); combo = [m for f in sorted(glob.glob(str(ROOT / "data/written/*combo*.tsv"))) for m in mixer.combos(f)]; wild, prompts, prose, said = mixer.plain(); other = prompts + prose; print(len(new), "marked,", len(ways), "short,", len(combo), "combos", flush=True)
    half = lambda m: zlib.crc32(m[0].lower().encode()) % 2; judged = {}
    for side in (0, 1):
        pools = [(.36, [m for m in new if half(m) == side]), (.12, [m for m in ways if half(m) == side]), (.26, [m for m in combo if half(m) == side]), (.12, T(wild)), (.02, T(other)), (.12, T(said))]
        mix = mixer.Mixer([p for p in pools if p[1]], seed=side); m = reader.fit(reader.Reader(BASE).cuda(), mix, mix.label, steps, size=32, lr=4e-5)
        for name, group in (("new", new), ("ways", ways), ("combo", combo)):
            rest = [i for i in range(len(group)) if half(group[i]) != side]
            for i, b in zip(rest, believes(m, [group[i] for i in rest])): judged[name, i] = b
        del m; torch.cuda.empty_cache()
    ok, doubt = {}, []
    for name, group in (("new", new), ("ways", ways), ("combo", combo)):
        fine = [i for i in range(len(group)) if good(judged[name, i])]; ok[name] = [group[i] for i in fine]; left = sorted(set(range(len(group))) - set(fine)); print(name, f"{len(fine)} of {len(group)} agreed", f"{time.time() - t0:.0f}s", flush=True)
        if name != "ways": doubt += [group[i] for i in left]
    random.Random(0).shuffle(doubt); json.dump(ok, open(out / "ok.json", "w")); json.dump(doubt, open(out / "doubt.json", "w")); print(len(doubt), "in doubt")


if __name__ == "__main__": main()
