"""The network, built from operations a font can do exactly. See build/net.py for the arithmetic.

finder   For every word: does a description start here, does it go on, is it a thing or an action?
         `heads` memories run along the text, half of them backwards. Each is one small number that
         is updated from its own last value and the current word.
namer    Which term is it? Every word of a description adds to the score of every term and the
         highest score wins, if it is high enough.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from build.net import END, FAINT, KEEPS, STEP, UNIT, WINDOW


class Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.round()
    @staticmethod
    def backward(ctx, g): return g


rnd = Round.apply


class Table(nn.Module):
    """Numbers per word: a share that follows from the meaning of the word, plus its own."""

    def __init__(self, know, outs, mean, spread):
        super().__init__(); self.know = [know]; self.line = nn.Parameter(torch.randn(know.shape[1], outs) * spread / know.shape[1] ** .5 / 2)
        self.own = nn.Parameter(torch.randn(len(know), outs) * spread + mean)

    def forward(self): return self.know[0] @ self.line + self.own


class Memory(nn.Module):
    """h = round(keep(word) * h + add(word)), a whole number from -STEP to STEP, each head on its own."""

    def __init__(self, know, heads, forward):
        """A sentence starts with empty memories. Backwards the sign at its end may already say something."""
        super().__init__(); stay = torch.ones(len(know), 1, device=know.device); stay[END] = 0; self.stay = [stay, stay if forward else stay * 0 + 1]; self.keep, self.add = Table(know, heads, 1., .5), Table(know, heads, 0., .25)
        self.exact = False

    def tables(self):
        k, a = self.keep().sigmoid() * self.stay[0], self.add() * self.stay[1] * STEP
        if self.exact:
            grid = torch.tensor(KEEPS, device=k.device); near = grid[(k.detach()[..., None] - grid).abs().argmin(-1)]
            k = k + (near - k).detach(); a = rnd(a).clamp(-STEP, STEP)
        return k, a

    def forward(self, ids):
        """The state after each word."""
        k, a = self.tables(); k, a = k[ids], a[ids]; h = torch.zeros_like(a[:, 0]); out = []
        for t in range(ids.shape[1]):
            h = k[:, t] * h + a[:, t]
            if self.exact: h = rnd(h)
            h = h.clamp(-STEP, STEP); out.append(h)
        return torch.stack(out, 1)


class Finder(nn.Module):
    OUT = 3

    def __init__(self, know, heads=64, kinds=16, window=WINDOW, back=None):
        """know: what is known about every word beforehand, one row per token. kinds: what a memory says also
        depends on which of so many kinds of word it says it about; the kinds are learned."""
        super().__init__(); fore = heads // 2 if back is None else heads - back; self.fore, self.back = Memory(know, fore, True), Memory(know, heads - fore, False); self.window = window
        self.near = nn.ModuleList(Table(know, self.OUT, 0., .05) for _ in window)
        self.kind = Table(know, kinds, 0., .3); self.mix = nn.Parameter(torch.randn(heads, 1, 2, self.OUT) * .1 + torch.randn(heads, kinds, 2, self.OUT) * .02)
        self.bias = nn.Parameter(torch.zeros(self.OUT)); self.exact = False

    def kinds(self):
        """One kind per word, as ones and zeros; the gradient sees the soft choice."""
        p = self.kind().softmax(-1); return F.one_hot(p.argmax(-1), p.shape[-1]).float() + p - p.detach()

    def says(self):
        """Points per memory, kind of word, level of the memory, output. In logits."""
        s = torch.arange(-STEP, STEP + 1, device=self.bias.device).float() / STEP; return torch.einsum("hkfo,sf->hkso", self.mix, torch.stack([s, s.abs()], -1))

    def set_exact(self, on): self.exact = self.fore.exact = self.back.exact = on

    def forward(self, ids, drop=0.):
        n, T = ids.shape; lens = (ids > 0).sum(1)
        flip = (lens[:, None] - 1 - torch.arange(T, device=ids.device)).clamp(min=0)
        turn = lambda x: x.gather(1, flip.view(n, T, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))
        f = F.pad(self.fore(ids), (0, 0, 1, 0))[:, :-1]              # what came before this word
        h = torch.cat([f, turn(self.back(turn(ids) * (ids > 0)))], -1)      # this word and what follows
        if self.training and drop: h = h * (torch.rand(n, 1, h.shape[-1], device=h.device) > drop) / (1 - drop)
        c = F.embedding(ids, self.kinds()); x = torch.stack([h, h.abs()], -1) / STEP                 # text, word, memory, 2
        if self.exact:
            # Whole points for every memory, so the rounding is part of what is learned.
            m = torch.einsum("ntk,hkfo->nthfo", c, self.mix); v = torch.einsum("nthf,nthfo->ntho", x, m); out = rnd(v * UNIT).clamp(-31, 31).sum(2) / UNIT + rnd(self.bias * UNIT) / UNIT
        else: out = torch.einsum("nthf,hkfo,ntk->nto", x, self.mix, c) + self.bias
        for o, e in zip(self.window, self.near):
            s = torch.roll(ids, -o, 1)
            if o > 0: s[:, T - o:] = 0
            if o < 0: s[:, :-o] = 0
            see = s > 0
            for step in range(*sorted((0, o))): see = see & (torch.roll(ids, -step, 1) != END)       # not into another sentence
            v = F.embedding(s, e()) * see[..., None]
            out = out + (rnd(v * UNIT).clamp(-31, 31) / UNIT if self.exact else v)
        return out                       # start, goes on, action

    def groups(self, lr):
        lines = [p for n, p in self.named_parameters() if n.endswith("line")]; rest = [p for n, p in self.named_parameters() if not n.endswith("line")]
        return [{"params": rest, "lr": lr}, {"params": lines, "lr": lr * .15}], [lr, lr * .15]

    def export(self):
        """Whole numbers for build.net.Net."""
        self.set_exact(True); out = {}
        with torch.no_grad():
            grid = torch.tensor(KEEPS, device=self.bias.device)
            for name, m in (("fore", self.fore), ("back", self.back)):
                k, a = m.tables(); out[name + "_keep"] = (k[..., None] - grid).abs().argmin(-1).cpu().numpy(); out[name + "_add"] = a.round().clamp(-STEP, STEP).int().cpu().numpy()
            out["mix"] = (self.says() * UNIT).round().clamp(-31, 31).int().cpu().numpy(); out["kind"] = self.kind().argmax(-1).int().cpu().numpy()      # memory, kind, level, output
            out["bias"] = (self.bias * UNIT).round().int().cpu().numpy(); out["window"] = list(self.window)
            out["near"] = torch.stack([(e() * UNIT).round().clamp(-31, 31) for e in self.near]).int().cpu().numpy()    # offset, word, output
        return out


def decode(z, ids):
    """Which words start a description, which go on with one. While one goes on, no other one starts. Sentences without any get another look, where faint starts count.
    One word is no description."""
    n, T = ids.shape; word = (ids > 0) & (ids != END); go = (z[..., 1] > 0) & word; sentence = (ids == END).cumsum(1)
    def run(start):
        prev = torch.zeros_like(start[:, 0]); s, i = [], []
        for t in range(T): on = prev & go[:, t]; a = start[:, t] & ~on; prev = a | on; s.append(a); i.append(on)
        s, i = torch.stack(s, 1), torch.stack(i, 1); return s & F.pad(i, (0, 1))[:, 1:], i
    s, i = run((z[..., 0] > 0) & word); has = torch.zeros(n, T + 1, device=ids.device).scatter_add_(1, sentence, s.float()) > 0
    s2, i2 = run((z[..., 0] * UNIT > -FAINT) & word & ~has.gather(1, sentence)); return s | s2, s | i | s2 | i2
