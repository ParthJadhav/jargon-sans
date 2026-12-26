"""A normal language model that reads whole messages: where are descriptions, and which terms do they mean? It is far too big for a font.
It suggests names to the labelling model (tools/label.py), learns from its labels, and then teaches the small network."""
import os, random, time

os.environ.setdefault("USE_HUB_KERNELS", "0"); os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from train.data import NAMES
from train.mixer import ACTION, ON, OUT, THING, words

N = len(NAMES)


class Reader(nn.Module):
    def __init__(self, base):
        super().__init__(); from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base, **({"add_prefix_space": True} if "Modern" in base or "roberta" in base else {})); self.enc = AutoModel.from_pretrained(base, dtype=torch.float32); d = self.enc.config.hidden_size
        self.tag, self.name = nn.Linear(d, 4), nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, N + 1))

    def forward(self, rows):
        """rows: lists of words -> one state per word."""
        q = self.tok([[w.strip() for w in r] for r in rows], is_split_into_words=True, padding=True, truncation=True, max_length=256, return_tensors="pt"); n = max(map(len, rows)); at = np.zeros((len(rows), n), dtype=np.int64)
        for i in range(len(rows)):
            for j, k in reversed(list(enumerate(q.word_ids(i)))):
                if k is not None: at[i, k] = j                                    # the first piece of every word
        q = q.to("cuda")
        with torch.autocast("cuda", torch.bfloat16): h = self.enc(input_ids=q["input_ids"], attention_mask=q["attention_mask"]).last_hidden_state
        return h.float().gather(1, torch.from_numpy(at).cuda()[..., None].expand(-1, -1, h.shape[-1]))

    def names(self, h, spans):
        """h: states. spans: [(row, first, last)] -> what each span is called, as logits."""
        c = F.pad(h.cumsum(1), (0, 0, 1, 0)); r, a, b = torch.tensor(spans, device=h.device).T
        return self.name((c[r, b + 1] - c[r, a]) / (b + 1 - a)[:, None])


    def see(self, rows):
        """What the words are, as chances, and the states to name spans with."""
        h = self(rows); return self.tag(h).softmax(-1), h

    def call(self, h, spans): return self.names(h, spans).softmax(-1)


class Panel:
    """Several readers whose chances are averaged."""

    def __init__(self, readers): self.readers = readers; self.enc = readers[0].enc
    def __call__(self, rows): return self.readers[0](rows)
    def see(self, rows): p, h = zip(*(m.see(rows) for m in self.readers)); return sum(p) / len(p), h
    def call(self, h, spans): return sum(m.call(x, spans) for m, x in zip(self.readers, h)) / len(h)


def load(paths):
    """What fit() left behind: {"base": the language model, "state": weights}. paths: one file, or several with commas between them."""
    out = []
    for path in paths.split(","): d = torch.load(path, map_location="cpu"); m = Reader(d["base"]).cuda(); m.load_state_dict(d["state"]); out.append(m.eval())
    return out[0] if len(out) == 1 else Panel(out)


def described(tags, src):
    """[(first, last, message)]"""
    out = []
    for i, s in enumerate(src):
        if s < 0: continue
        if out and out[-1][2] == s and out[-1][1] == i - 1 and tags[i] == ON: out[-1][1] = i
        else: out.append([i, i, s])
    return out


def fit(m, mix, label, steps, size=32, lr=3e-5, head=5e-4, log=1000, test=None, soft=None):
    """mix.one() -> words, tags, source. label: source -> term."""
    o = torch.optim.AdamW([{"params": m.enc.parameters(), "lr": lr}, {"params": [*m.tag.parameters(), *m.name.parameters()], "lr": head}], weight_decay=.01, fused=True)
    s = torch.optim.lr_scheduler.OneCycleLR(o, [lr, head], steps, pct_start=.08); t0 = time.time(); m.train(); rnd = random.Random(1); w = torch.tensor([1., 2., 2., 1.]).cuda(); total = 0
    parts = 2 if m.enc.config.hidden_size > 768 else 1                         # a large model reads half of the messages at a time
    for k in range(1, steps + 1):
        for _ in range(parts):
            b = [mix.one() for _ in range(size // parts)]; h = m([x[0] for x in b]); spans, y = [], []
            for i, (words, tags, src) in enumerate(b):
                for a, e, j in described(tags, src):
                    n = e + 1 - a                                              # the small network does not always find all of it
                    if n > 4 and rnd.random() < .3: cut = rnd.randint(1, max(1, n // 4)); a, e = (a + cut, e) if rnd.random() < .5 else (a, e - cut)
                    elif rnd.random() < .15: a, e = max(0, a - rnd.randint(0, 3)), min(len(words) - 1, e + rnd.randint(0, 3))
                    spans.append((i, a, e)); y.append(label[j])
                free = [z for z in range(len(src)) if src[z] < 0]
                if len(free) > 3 and rnd.random() < .5:
                    a = rnd.choice(free); e = a
                    while e + 1 < len(src) and src[e + 1] < 0 and e - a < 12: e += 1
                    if e - a > 1: spans.append((i, a, e)); y.append(N)
            t = torch.tensor([x[1] + [-100] * (h.shape[1] - len(x[1])) for x in b]).cuda(); l = F.cross_entropy(m.tag(h).transpose(1, 2), t, weight=w)
            if spans: l = l + .5 * F.cross_entropy(m.names(h, spans), torch.tensor(y).cuda(), label_smoothing=.05)
            (l / parts).backward(); total += l.item() / parts
        nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); s.step(); o.zero_grad(set_to_none=True)
        if k % log == 0:
            print(f"  reader {k} loss {total / log:.3f} {time.time() - t0:.0f}s", flush=True); total = 0
            if test and (k == steps or k % (4 * log) == 0): m.eval(); test(m); m.train()
    m.eval(); return m


@torch.no_grad()
def read(m, texts, bar=.5, on=.5, size=64):
    """[(words with places, [(first, last, action?, how sure it is a description, chances of the names)])] in the order of texts."""

    W = [words(t) or [("x", 0, 0)] for t in texts]; order = sorted(range(len(W)), key=lambda i: len(W[i])); out = [None] * len(W)
    for z in range(0, len(order), size):
        part = order[z:z + size]; p, h = m.see([[x[0] for x in W[i]] for i in part]); p = p.cpu(); spans = []
        for r, i in enumerate(part):
            go = False
            for k in range(len(W[i])):
                q = p[r, k]; start = (q[THING] + q[ACTION]).item()
                if start > bar and not (go and q[ON] > start): spans.append([r, k, k, bool(q[ACTION] > q[THING]), start]); go = True
                elif go and q[OUT] < on: spans[-1][2] = k
                else: go = False
        n = m.call(h, [s[:3] for s in spans]).cpu() if spans else []
        for r, i in enumerate(part): out[i] = (W[i], [(a, b, do, sure, n[j]) for j, (x, a, b, do, sure) in enumerate(spans) if x == r and b > a])
    return out


@torch.no_grad()
def suggest(m, texts, k=12, size=64):
    """The terms that could be meant anywhere in each text, the likeliest first."""

    W = [words(t) or [("x", 0, 0)] for t in texts]; order = sorted(range(len(W)), key=lambda i: len(W[i])); out = [None] * len(W)
    for z in range(0, len(order), size):
        part = order[z:z + size]; _, h = m.see([[x[0] for x in W[i]] for i in part]); spans = []
        for r, i in enumerate(part):
            n = len(W[i]); spans += [(r, 0, n - 1)] + [(r, a, min(n, a + L) - 1) for L in (4, 8, 14) for a in range(0, max(1, n - L // 2), 2)]
        p = m.call(h, spans); row = torch.tensor([s[0] for s in spans]).cuda(); best = torch.zeros(len(part), N + 1).cuda().index_reduce_(0, row, p, "amax")[:, :N]; top = best.topk(k)
        for r, i in enumerate(part): out[i] = [NAMES[t] for t in top.indices[r].tolist()]
    return out


def exam(m, files="abcd", bars=(.35, .5, .65), on=.5):
    """Real requests, read by the big model alone."""
    from tests import real
    rows = {f: [r for r in real.rows(f)] for f in files}; said = [r[0] for f in files for r in rows[f]]
    for bar in bars:
        got = dict(zip(said, read(m, said, bar, on)))
        for need in (.3, .5):
            look = lambda s: [NAMES[q[:N].argmax()] for *_, q in got[s][1] if q[:N].max() > need]
            c = [real.score(f, look) for f in files]; print(f"    starts > {bar}, name > {need}:", " | ".join(f"{f} {x['caught'] / x['in font']:.0%} wrong {x['wrong term']} plain {x['plain changed']}/{x['plain']}" for f, x in zip(files, c)), flush=True)


@torch.no_grad()
def samples(m, mix, many, size=256):
    """Mixed texts and what the reader thinks of every word: does a description of a thing or an action start there, or go on?"""
    # Store contiguous labels, sources and probabilities instead of saving a
    # separate tensor and two Python lists for each of 800,000 messages.
    rows = sorted((mix.one() for _ in range(many)), key=lambda x: len(x[0]))
    total = sum(len(r[0]) for r in rows)
    tags = np.empty(total, dtype=np.uint8)
    src = np.empty(total, dtype=np.int32)
    soft = np.empty((total, 4), dtype=np.float16)
    words, offset = [], 0
    for i in range(0, len(rows), size):
        part = rows[i:i + size]
        p = m.see([x[0] for x in part])[0].half().cpu().numpy()
        for q, (w, t, ids) in zip(p, part):
            stop = offset + len(w)
            tags[offset:stop], src[offset:stop], soft[offset:stop] = t, ids, q[:len(w)]
            offset = stop
            words.append(w)
        if i % (size * 400) == 0: print(f"  read {i + len(part)}/{many}", flush=True)
    return dict(words=words, tags=torch.from_numpy(tags), src=torch.from_numpy(src),
                soft=torch.from_numpy(soft), label=mix.label)


@torch.no_grad()
def opinions(m, rows, found, size=256):
    """What the reader calls each proposal of the small network. rows: lists of words. found: [(row, first, last)], sorted by row. -> (proposals, N + 1), half precision"""
    out, by = torch.zeros(len(found), N + 1, dtype=torch.half), {}
    for k, (r, a, b) in enumerate(found): by.setdefault(r, []).append((k, a, b))
    order = sorted(by, key=lambda r: len(rows[r]))
    for z in range(0, len(order), size):
        part = order[z:z + size]; _, h = m.see([rows[r] for r in part]); at = [(i, a, b) for i, r in enumerate(part) for _, a, b in by[r]]; which = [k for r in part for k, _, _ in by[r]]
        out[which] = m.call(h, at).half().cpu()
        if z % (size * 400) == 0: print(f"  named {z + len(part)}/{len(order)} rows", flush=True)
    return out
