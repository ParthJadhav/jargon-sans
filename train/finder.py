"""Train the part that finds descriptions, on what the reader says about hundreds of thousands of mixed texts."""
import difflib, time

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from tests import real
from train.model import decode


class Samples:
    """ids, and per word how likely it starts a description, goes on with one, and names an action."""

    def __init__(self, vocab, d, trust=.7, longest=90, device="cuda"):
        n = len(d["words"]); self.ids = torch.zeros(n, longest, dtype=torch.short if len(vocab) < 32768 else torch.int); self.p = torch.zeros(n, longest, 4); self.src = torch.full((n, longest), -1, dtype=torch.int)
        look = {}
        # Older sample files have one tensor per message. New files are
        # packed in message order, with the row lengths given by words.
        packed = isinstance(d["soft"], torch.Tensor)
        if packed:
            tags, soft, sources = (d[k].numpy() for k in ("tags", "soft", "src"))
        offset = 0
        ids, src, probs = self.ids.numpy(), self.src.numpy(), self.p.numpy()
        hard = np.eye(4, dtype=np.float32) * (1 - trust)
        for i, words in enumerate(d["words"]):
            row = []
            for w in words:
                if w not in look: look[w] = vocab.look(w) if w[0].isalnum() else vocab.end if w[-1] == " " else vocab.stop
                row.append(look[w])
            m = min(len(row), longest)
            ids[i, :m] = row[:m]
            if packed:
                span = slice(offset, offset + m)
                src[i, :m] = sources[span]
                probs[i, :m] = trust * soft[span].astype(np.float32) + hard[tags[span]]
                offset += len(words)
            else:
                src[i, :m] = d["src"][i][:m]
                probs[i, :m] = trust * d["soft"][i][:m].float().numpy() + hard[d["tags"][i][:m]]
        if packed: assert offset == len(tags) == len(sources) == len(soft)
        self.ids, self.p = self.ids.to(device), self.p.half().to(device); self.n = (self.ids > 0).sum(1)

    def batch(self, size):
        """Texts of about the same length, so that little time goes into padding."""
        a = torch.randint(0, len(self.ids) - size * 4, (1,)).item(); pick = a + torch.randperm(size * 4, device=self.ids.device)[:size]; m = int(self.n[pick].max()); return self.ids[pick, :m].long(), self.p[pick, :m].float()


def loss(z, p, ids, more=2.):
    real_ = (ids > 0).float(); start, on = p[..., 1] + p[..., 2], p[..., 3]; before = F.pad(1 - p[..., 0], (1, 0))[:, :-1]
    a = F.binary_cross_entropy_with_logits(z[..., 0], start, reduction="none", pos_weight=torch.tensor(more, device=z.device))
    b = F.binary_cross_entropy_with_logits(z[..., 1], on, reduction="none"); care = real_ * before + .02 * real_        # a new description right behind another: the one before does not go on
    c = F.binary_cross_entropy_with_logits(z[..., 2], p[..., 2] / start.clamp(min=1e-3), reduction="none") * start
    return (a * real_).sum() / real_.sum() * 6 + (b * care).sum() / care.sum() + c.sum() / start.sum().clamp(min=1) * .3


def parts(files=("a", "b")):
    """The described part of real requests with one term: [(request, from, to, names)]"""
    out = []
    for f in files:
        for said, want, terms, _ in real.rows(f):
            if len(terms) != 1 or not terms[0]: continue
            a, b = said.split(" "), want.split(" "); ops = [o for o in difflib.SequenceMatcher(None, a, b, False).get_opcodes() if o[0] != "equal" and o[2] > o[1]]
            if ops: at = len(" ".join(a[:ops[0][1]])); out.append((said, at, len(" ".join(a[:ops[-1][2]])), terms[0]))
    return out


@torch.no_grad()
def judge(f, vocab, plain, shift=0., size=96):
    """Real requests: is the description touched, is most of it covered? Ordinary chat: how often is something found?"""
    f.eval(); R = parts(); touched = covered = false = 0
    def spans(texts):
        toks = [vocab.read(t) for t in texts]; m = max(map(len, toks)); ids = torch.tensor([[t[0] for t in x] + [0] * (m - len(x)) for x in toks], device="cuda"); z = f(ids); z[..., 0] += shift; s, i = decode(z, ids)
        for x, a, b in zip(toks, s.tolist(), i.tolist()):
            got = []
            for k, t in enumerate(x):
                if a[k]: got.append([t[1], t[2], 1])
                elif b[k]: got[-1][1] = t[2]; got[-1][2] += 1
            yield [g[:2] for g in got if g[2] > 1]
    for (_, a, b, _), got in zip(R, (g for i in range(0, len(R), size) for g in spans([r[0] for r in R[i:i + size]]))):
        best = max([(min(b, y) - max(a, x)) / (b - a) for x, y in got], default=0); touched += best > 0; covered += best >= .6
    for i in range(0, len(plain), size): false += sum(len(g) for g in spans(plain[i:i + size]))
    f.train(); return dict(touched=round(touched / len(R), 3), covered=round(covered / len(R), 3), false_per_1000=round(false / sum(len(t.split()) for t in plain) * 1000, 2))


def train(f, data, vocab, plain, steps=4000, lr=4e-3, size=256, drop=.1, blank=.05, log=1000, exact_from=.6, more=2.):
    parts_, top = f.groups(lr); opt = torch.optim.AdamW(parts_, weight_decay=1e-3, fused=True); plan = torch.optim.lr_scheduler.OneCycleLR(opt, top, steps, pct_start=.1); t0 = time.time(); f.train()
    for k in range(1, steps + 1):
        f.set_exact(k > steps * exact_from); ids, p = data.batch(size); ids = torch.where((torch.rand(ids.shape, device=ids.device) < blank) & (ids > 3), 1, ids)
        l = loss(f(ids, drop), p, ids, more); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(f.parameters(), 1.); opt.step(); plan.step()
        if k % log == 0 or k == steps: print(f"  finder {k:5} loss {l.item():.3f} {time.time() - t0:.0f}s", judge(f, vocab, plain), flush=True)
    return f


@torch.no_grad()
def proposals(f, data, shift=0., size=1024):
    """Every description the finder sees in the samples: [(sample, first word that is read, first of the description, last word that is read, description or -1, how sure, last of the description)], plus the real ones it missed."""
    from build.net import SURE, UNIT, reach
    f.eval(); out = []; ids_all, src_all = data.ids.cpu().numpy(), data.src.numpy()
    for a in range(0, len(data.ids), size):
        m = int(data.n[a:a + size].max()); ids = data.ids[a:a + size, :m].long(); z = f(ids); z[..., 0] += shift; s, i = decode(z, ids); s, i = s.cpu().numpy(), i.cpu().numpy(); sure = sum((z[..., 0] * UNIT > x).int() for x in SURE).sub(1).clamp(min=0).cpu().numpy()
        for r in range(len(ids)):
            src, row = src_all[a + r], ids_all[a + r]; seen, found = set(), []
            for w in s[r].nonzero()[0]:
                e = w
                while e + 1 < m and i[r][e + 1] and not s[r][e + 1]: e += 1
                if e > w: found.append((int(w), int(e)))
            real_ = int((row > 0).sum())
            for (w, e), (x, y) in zip(found, reach(row[:real_], found)):
                inside = src[w:e + 1]; got = inside[inside >= 0]
                if len(got):
                    k = int(got[0]) if (got == got[0]).all() else int(max(set(got.tolist()), key=got.tolist().count)); share = (inside == k).sum() / max(1, (src == k).sum())
                    if share >= .4: out.append((a + r, x, w, y, k, sure[r][w], e)); seen.add(k)
                else: out.append((a + r, x, w, y, -1, sure[r][w], e))
            for k in set(src[src >= 0].tolist()) - seen:
                at = (src == k).nonzero()[0]; w, e = int(at[0]), int(at[-1]); alone = [s_ for s_ in found if s_[1] < w or s_[0] > e]; spans = sorted([*alone, (w, e)]); x, y = reach(row[:real_], spans)[spans.index((w, e))]; out.append((a + r, x, w, y, k, sure[r][w], e))
    f.train(); return out
