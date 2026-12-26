"""Train the whole network and save the whole numbers the font is built from. usage: run.py READER SAMPLES.pt OUT.pkl [seed]"""
import pickle, sys, time
from pathlib import Path

import numpy as np, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from build.net import Net
from build.vocab import Vocab
from tests import real
from train import finder, namer, reader
from train.data import NAMES, chat
from train.model import Finder

N = len(NAMES); NEED, BAR, WIDE_BAR, TOPICS, AREAS = 35, 27, 24, 144, 16
MISS, WIDE_MISS = 250., 600.      # shutting out the right term costs so much more than opening a group for nothing
MEMORIES, KINDS, SHIFT, NAMERS = 32, 32, 1., 4
RARE, HANDICAP = ROOT / "data/rare.txt", 3        # terms few people ask for start this much lower, so that they do not win from the common ones when both fit
TERM_L1 = 3e-7                   # retain less frequent wording in the larger corpus
GATE_L1 = 1e-4                    # few points per group: that opens the right ones more often, and they take little space


def alike(v, k, seed=0):
    """Rows that are alike belong together: k-means with a limit per group. -> the group of each row"""
    n = len(v); g = torch.Generator().manual_seed(seed); w = F.normalize(v.float().cpu(), dim=1); c = w[torch.randperm(n, generator=g)[:k]]; cap = int(np.ceil(n / k * 1.35))
    for _ in range(40):
        sim = w @ F.normalize(c, dim=1).T; own = torch.full((n,), -1); room = [cap] * k
        for i in sim.max(1).values.argsort(descending=True).tolist():
            for j in sim[i].argsort(descending=True).tolist():
                if room[j]: own[i] = j; room[j] -= 1; break
        c = torch.stack([w[own == j].mean(0) if (own == j).any() else w[torch.randint(n, (1,), generator=g)[0]] for j in range(k)])
    return own


@torch.no_grad()
def rivals(m, data, less, many=60000, floor=22):
    """What every term makes of the same descriptions, as shares: terms that score for the same ones are close. -> one row per term"""
    pick = torch.randperm(len(data.x))[:many].cuda(); s = torch.cat([(m(data.x[i], data.sure[i]) - less - floor).clamp(min=0) for i in pick.split(2048)]); return (s / (s.sum(1, keepdim=True) + 20)).T.cpu()


def gates(m, train, test, know, less, topics=TOPICS, areas=AREAS, miss=MISS, wide_miss=WIDE_MISS, sparse=GATE_L1):
    """Sort the terms into topics and the topics into areas, and learn when each is worth scoring."""
    said, there = namer.answers(m, train, NEED - 3, less), namer.answers(m, test, NEED - 3, less); v = rivals(m, train, less); own = alike(v, topics)
    gw, gb, gs = namer.gate(train, said, know, own, topics, BAR, miss=miss, l1=sparse, test=(test, there)).export(); area = alike(torch.stack([v[own == c].mean(0) for c in range(topics)]), areas)
    aw, ab, as_ = namer.gate(train, said, know, area[own], areas, WIDE_BAR, miss=wide_miss, l1=sparse, test=(test, there)).export()
    return dict(gate=gw, gate_bias=gb, gate_sure=gs, bar=BAR, topics=[(own == c).nonzero()[:, 0].tolist() for c in range(topics)], wide=aw, wide_bias=ab, wide_sure=as_, wide_bar=WIDE_BAR, areas=[(area == x).nonzero()[:, 0].tolist() for x in range(areas)])


def ordinary(): return [l for l in chat()[:4000] if 3 <= len(l.split()) <= 80]


def report(V, net, say=print):
    """Real requests and ordinary chat at every score that could be needed."""
    look = lambda text: [(NAMES[t], score) for *_, t, score in net.read([x[0] for x in V.read(text)]) if t is not None]; chat_ = ordinary()[:1500]; words = sum(len(t.split()) for t in chat_)
    keep, net.n["need"] = net.n["need"], 28; seen = {r[0]: look(r[0]) for f in "abcd" for r in real.rows(f)}; idle = [s for t in chat_ for _, s in look(t)]; net.n["need"] = keep; say("need: caught, wrong terms, plain requests changed, terms per 1000 words of chat")
    for need in range(30, 50, 2):
        c = [real.score(f, lambda t: [n for n, s in seen[t] if s > need]) for f in "abcd"]; total = lambda k: sum(x[k] for x in c)
        print(f"    {need}: {total('caught')}/{total('in font')} ({' '.join(format(x['caught'] / x['in font'], '.0%') for x in c)}), {total('wrong term')}, {total('plain changed')}/{total('plain')}, {sum(s > need for s in idle) / words * 1000:.2f}", flush=True)


def main():
    t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:5.0f}s", *a, flush=True); torch.manual_seed(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    d = torch.load(sys.argv[2], weights_only=False); V = Vocab.build(d["texts"], d["ordinary"]); say(len(V), "tokens,", sum(map(len, V.groups)), "spellings"); big = reader.load(sys.argv[1])
    know = namer.meanings(V); data, held, skip = finder.Samples(V, d["train"]), finder.Samples(V, d["held"]), namer.quiet(V)
    f = Finder(know, MEMORIES, KINDS, back=MEMORIES // 2).cuda(); finder.train(f, data, V, ordinary(), 6000, log=3000); print("   ", f"with {SHIFT} more:", finder.judge(f, V, ordinary(), SHIFT)); say("finder done")
    with torch.no_grad(): f.bias[0] += SHIFT                       # propose freely: the namer turns down what is nothing
    def regions(s, name):
        found = finder.proposals(f, s)
        say(name, len(found), "proposals, asking the readers")
        requests = [(x[0], x[2], x[6]) for x in found]
        opinions = reader.opinions(big, d[name]["words"], requests)
        return namer.Regions(found, s.ids, d[name]["label"], N, opinions, skip)
    train, test = regions(data, "train"), regions(held, "held")
    know = namer.usage(V, big, d["train"]["words"])
    del big, data, held, d["train"], d["held"]
    torch.cuda.empty_cache()
    say(len(train.y), "proposals,", round((train.row < 0).float().mean().item(), 2), "of them nothing")
    # Average the four classifiers, keeping only the running sum in memory.
    for index in range(NAMERS):
        run = namer.train(train, N, know, N, NEED, test=test, l1=TERM_L1)
        if index == 0:
            m = run
        else:
            with torch.no_grad():
                for p, q in zip(m.parameters(), run.parameters()): p.add_(q)
        del run
    with torch.no_grad():
        for p in m.parameters(): p.div_(NAMERS)
    rare = set(RARE.read_text().splitlines())
    w, b, sure = m.export()
    less = HANDICAP * np.array([n in rare for n in NAMES])
    say("terms done")
    torch.save(dict(finder=f.state_dict(), namer=m.state_dict()), sys.argv[3] + ".pt"); net = Net(f.export(), dict(weight=w, bias=np.clip(b - less, 0, None), sure=sure, need=NEED) | gates(m, train, test, know, torch.tensor(less).cuda()), V); say("groups done")
    net.habits([[t[0] for t in V.read(x)] for x in ordinary()[:150] + d["texts"][:150]]); pickle.dump((V.groups, net.f, net.n), open(sys.argv[3], "wb")); report(V, net, say)


if __name__ == "__main__": main()
