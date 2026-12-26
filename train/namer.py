"""Train the part that names descriptions. Scores are the font's: whole numbers, kept between 0 and TOP after every word."""
import time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from build.net import SURE, TOP
from train.model import rnd

LOW, HIGH = -14, 17              # what one word can add
SCALE = .3                       # one point of score, as a logit
START = 20                       # where scores start, roughly: room for words that speak against a term
SHARED = .075                    # how fast the share that follows from meaning learns, next to the words' own points
LONG = 64                        # words that are read, at most
QUIET = "the to a , i and of it for make in can that is so my on want they need".split()       # the most common words say little about any term. Without them the namer does better, and the font has less to do.


def quiet(vocab): return [vocab.stop if w == "," else vocab.index[w] for w in QUIET]


@torch.no_grad()
def meanings(vocab, base="BAAI/bge-base-en-v1.5"):
    """What a language model knows about every word on its own. Words the messages rarely use get their points from words like them."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base); enc = AutoModel.from_pretrained(base, dtype=torch.float16).cuda().eval(); out = []
    for i in range(0, len(vocab), 256):
        q = tok([" ".join(g[:3]) for g in vocab.groups[i:i + 256]], padding=True, return_tensors="pt").to("cuda"); h = enc(**q).last_hidden_state; a = q["attention_mask"][..., None]; out.append(((h * a).sum(1) / a.sum(1)).float())
    e = torch.cat(out); e = (e - e.mean(0)) / (e - e.mean(0)).std(); e[:5] = 0; return e


@torch.no_grad()
def usage(vocab, m, texts, most=60000, size=256):
    """What the reader makes of every word where it is really used: its states, averaged over many texts. texts: lists of words.
    Words that never turn up there are read on their own."""
    d = m.enc.config.hidden_size; total, count, look = torch.zeros(len(vocab), d, device="cuda"), torch.zeros(len(vocab), device="cuda"), {}; rows = sorted(texts[::max(1, len(texts) // most)], key=len)
    def at(w):
        if w not in look: look[w] = vocab.look(w) if w[0].isalnum() else vocab.end if w[-1] == " " else vocab.stop
        return look[w]
    for z in range(0, len(rows), size):
        part = rows[z:z + size]; h = m(part); ids = torch.tensor([[at(w) for w in r] + [0] * (h.shape[1] - len(r)) for r in part], device="cuda").flatten(); total.index_add_(0, ids, h.flatten(0, 1)); count.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float))
    alone = torch.cat([m([g[:1] for g in vocab.groups[z:z + size]])[:, 0] for z in range(0, len(vocab), size)]); e = (total + 2 * alone) / (count + 2)[:, None]; seen = count > 5
    e = (e - e[seen].mean(0)) / (e[seen] - e[seen].mean(0)).std(); e[:5] = 0; e[quiet(vocab)] = 0; return e


class Scores(nn.Module):
    """One running score per output. The points of a word: what follows from its meaning, plus its own."""

    def __init__(self, know, outs):
        super().__init__(); self.register_buffer("know", know); self.line = nn.Parameter(torch.zeros(know.shape[1], outs)); self.own = nn.Parameter(torch.zeros(len(know), outs))
        self.bias = nn.Parameter(torch.full((outs,), START * SCALE)); self.sure = nn.Parameter(torch.zeros(len(SURE))); self.exact = False

    def groups(self, lr): return [{"params": [self.own, self.bias, self.sure], "lr": lr}, {"params": [self.line], "lr": lr * SHARED}], [lr, lr * SHARED]
    def size(self): return SCALE * self.table.abs().sum(), (self.line ** 2).sum()

    def points(self):
        w, b = (self.know @ self.line + self.own) / SCALE, self.bias / SCALE; self.table = w
        if self.exact: w, b = rnd(w), rnd(b)
        return w.clamp(LOW, HIGH), b.clamp(0, TOP)

    def forward(self, ids, sure):
        """ids: the words, padded with 0. sure: how sure the finder was of each, 0 to 4."""
        w, b = self.points(); w = torch.cat([w.new_zeros(1, w.shape[1]), w[1:]])                        # padding adds nothing
        more = self.sure / SCALE; s = (b + (rnd(more) if self.exact else more)[sure][:, None]).clamp(0, TOP)
        for t in range(ids.shape[1]):
            n = s + F.embedding(ids[:, t], w); s = n + (n.clamp(0, TOP) - n).detach() if not self.exact else n.clamp(0, TOP)
        return s

    def export(self):
        self.exact = True; w, b = self.points(); w[0] = 0
        return tuple(x.detach().round().int().cpu().numpy() for x in (w, b, self.sure / SCALE))


class Regions:
    """What the namer reads: a description the finder proposed and the words before it."""

    def __init__(self, found, ids, label, none, soft=None, skip=(), device="cuda"):
        """found: from finder.proposals(). label: description -> term. none: the label for "nothing". ids: the tokens of the samples. soft: what the reader thinks of each. skip: tokens that are not read."""
        ids, heard = ids.cpu().numpy(), np.ones(1 << 16, bool); heard[list(skip)] = False; rows = [ids[r, a:e + 1] for r, a, _, e, *_ in found]; rows = [w[heard[w]] for w in rows]; fits = [len(w) <= LONG for w in rows]
        self.x = torch.zeros(sum(fits), LONG, dtype=torch.long); found = [f for f, ok in zip(found, fits) if ok]; self.soft = None if soft is None else soft[torch.tensor(fits)].to(device)
        for i, w in enumerate(w for w, ok in zip(rows, fits) if ok): self.x[i, :len(w)] = torch.from_numpy(w.astype(np.int64))
        self.x = self.x.to(device); self.row, self.sure = (torch.tensor([int(f[k]) for f in found], device=device) for k in (4, 5)); self.y = torch.tensor([label[f[4]] if f[4] >= 0 else none for f in found], device=device)


def balance(y, none, share):
    """How often each example is drawn: rare terms more, and a fixed share of "nothing"."""
    count = torch.bincount(y, minlength=none + 1).float(); p = 1 / count[y].clamp(min=30) ** .7; p[y == none] = p[y < none].sum() / count[none].clamp(min=1) * share / (1 - share); return p


def train(data, none, know, outs, need, steps=4000, size=1024, lr=.02, drop=.1, l1=8e-7, test=None, log=4000, trust=.6, exact_from=.5, share=.3):
    """outs scores, and "nothing" always has `need` points. data.soft: what the reader thinks of each proposal."""
    m = Scores(know, outs).cuda(); parts, top = m.groups(lr); o = torch.optim.Adam(parts, fused=True); s = torch.optim.lr_scheduler.OneCycleLR(o, top, steps, pct_start=.1); t0 = time.time(); p = balance(data.y, none, share)
    for k in range(1, steps + 1):
        m.exact = k > steps * exact_from; pick = torch.multinomial(p, size, replacement=True); x = data.x[pick]; x = x[:, :int((x > 0).sum(1).max())]; x = x * (torch.rand(x.shape, device=x.device) > drop)
        y = data.y[pick]; hard = F.one_hot(y, none + 1).float()
        want = (1 - trust) * hard + trust * data.soft[pick].float()
        q = torch.cat([m(x, data.sure[pick]), torch.full((size, 1), float(need) + .5, device=x.device)], 1)
        l = -(want * F.log_softmax(q * SCALE, -1)).sum(-1).mean(); a, b = m.size(); l = l + l1 * a + 1e-5 * b; o.zero_grad(set_to_none=True); l.backward(); o.step(); s.step()
        if k % log == 0 and test: print(f"  namer {k} loss {l.item():.3f} {time.time() - t0:.0f}s", judge(m, test, need), flush=True)
    return m


@torch.no_grad()
def answers(m, data, need, less=None):
    """What the namer says to every example: a term, or -1. less: points taken off each term."""
    out = []
    for i in range(0, len(data.x), 2048): v, t = (m(data.x[i:i + 2048], data.sure[i:i + 2048]) - (0 if less is None else less)).max(1); out.append(torch.where(v > need, t, -1))
    return torch.cat(out)


def gate(data, said, know, own, outs, bar, steps=3000, size=1024, lr=.02, drop=.05, l1=1e-4, miss=250., share=.3, test=None):
    """Which group of terms is worth scoring? Its score has to beat the bar whenever the namer's answer is in it. said: from answers(). own: term -> group. miss: how much worse it is to shut out the
    answer than to open a group for nothing. test: (data, said) to report on."""
    m = Scores(know, outs).cuda(); parts, top = m.groups(lr); o = torch.optim.Adam(parts, fused=True); s = torch.optim.lr_scheduler.OneCycleLR(o, top, steps, pct_start=.1); own = torch.cat([own.cuda(), torch.tensor([outs]).cuda()]); y = own[said]; p = balance(y, outs, share)
    for k in range(1, steps + 1):
        m.exact = k > steps * .5; pick = torch.multinomial(p, size, replacement=True); x = data.x[pick]; x = x[:, :int((x > 0).sum(1).max())]; x = x * (torch.rand(x.shape, device=x.device) > drop)
        l = F.binary_cross_entropy_with_logits((m(x, data.sure[pick]) - bar - .5) * SCALE, F.one_hot(y[pick], outs + 1).float()[:, :-1], pos_weight=torch.tensor(miss).cuda(), reduction="sum") / size; a, b = m.size(); l = l + l1 * a + 1e-5 * b
        o.zero_grad(set_to_none=True); l.backward(); o.step(); s.step()
    if test:
        d, t = test; t = own[t]; some = t < outs
        with torch.no_grad(): is_open = torch.cat([m(d.x[i:i + 2048], d.sure[i:i + 2048]) > bar for i in range(0, len(d.x), 2048)])
        print(f"  {outs} groups: the answer's is open {is_open[some].gather(1, t[some, None]).float().mean():.1%}, open on average {is_open.sum(1).float().mean():.1f}, points {int((m.points()[0].round() != 0).sum())}", flush=True)
    return m


@torch.no_grad()
def judge(m, test, need):
    s = torch.cat([m(test.x[i:i + 2048], test.sure[i:i + 2048]) for i in range(0, len(test.x), 2048)]); none = test.row < 0; share = lambda v: round(v.float().mean().item(), 3)
    top = s.max(1); right = (top.indices == test.y) & (top.values > need)
    return dict(named=share(right[~none]), wrong=share(((top.values > need) & ~right)[~none]), top3=share((s.topk(3).indices == test.y[:, None]).any(1)[~none]), for_nothing=share(top.values[none] > need), weights=int((m.points()[0].round() != 0).sum()))
