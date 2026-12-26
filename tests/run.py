"""Every check on the font that ships. usage: python -m tests.run [name ...]"""
import json, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import uharfbuzz as hb

from build.__main__ import ROOT, model
from build.net import KINDS, SENSITIVITY, draw, form
from tests import real
from tools import negatives
from tools.shape import Reader

FONT = ROOT / "dist/reader.ttf"
NAMES = json.loads((ROOT / "dist/glyphs.json").read_text())


def reader(): return Reader(FONT, NAMES)
def spans(text): return re.findall(r"\[(.*?)\]", text)
def written(terms):
    """What the font writes -> the name of the term."""
    return {form(t, k).lower(): t.name for t in terms for k in KINDS}


def said(n, seed=0):
    """Descriptions in whole sentences, from the messages the network learned from."""
    lines = (ROOT / "data/examples.tsv").read_text().splitlines(); return [l.split("\t")[1] for l in random.Random(seed).sample(lines, min(n, len(lines)))]


def notes():
    """The public font annotates the phrase while leaving all its letters in place."""
    font = Reader(ROOT / "dist/JargonSans-Variable.ttf", NAMES)
    ref, bad = reader(), []
    cases = list(json.loads((ROOT / "data/dictionary.json").read_text()).values())
    cases += ["Wait until I stop typing.", "Let me jump just after leaving a ledge."]
    for text in cases:
        drawn = font.read(text)
        if drawn != ref.read(text, ss13=True) or re.sub(r"<(?:ul|note)\.[^>]+>", "", drawn) != text:
            bad.append(f"{text!r} lost letters or changed the annotation")
    return not bad, f"{len(cases)} phrases compared to the reference notes", bad


def sentences():
    """What people type, and what the finished font should draw."""
    R, bad, n = reader(), [], 0
    for line in (ROOT / "tests/sentences.tsv").read_text().splitlines():
        if not line.strip() or line.startswith("#"): continue
        text, want = line.split("\t")[:2]; n += 1; got = R.read(text, mark="")
        if got != want: bad.append(f"said {text}\n     want {want}\n     got  {R.read(text)}")
    return not bad, f"{n - len(bad)}/{n} as expected", bad


def off():
    """With calt off the font is Geist, glyph for glyph and unit for unit, at every weight."""
    ours, theirs = (hb.Font(hb.Face(hb.Blob.from_file_path(str(p)))) for p in (FONT, ROOT / "sources/Geist-Variable.ttf"))
    text = negatives.held("prompts")[:1500] + said(300); bad = []
    for weight in (100, 400, 637, 900):
        for f in (ours, theirs): f.set_variations({"wght": weight})
        for s in text:
            out = []
            for f in (ours, theirs):
                b = hb.Buffer(); b.add_str(s); b.guess_segment_properties(); hb.shape(f, b, {"calt": False})
                out.append([(i.codepoint, i.cluster, p.x_advance, p.x_offset) for i, p in zip(b.glyph_infos, b.glyph_positions)])
            if out[0] != out[1]: bad.append(f"{weight} {s}")
    return not bad, f"{len(text) * 4} lines identical to Geist", bad


def untouched():
    """Text the font has nothing to say about keeps Geist's glyphs and spacing."""
    ours, theirs = (hb.Font(hb.Face(hb.Blob.from_file_path(str(p)))) for p in (FONT, ROOT / "sources/Geist-Variable.ttf"))
    R, bad, n = reader(), [], 0
    for s in negatives.held("web")[:1000] + negatives.held("prompts")[:1000]:
        if "[" in s or "[" in R.read(s): continue
        out = []
        for f in (ours, theirs):
            b = hb.Buffer(); b.add_str(s); b.guess_segment_properties(); hb.shape(f, b)
            out.append([(i.codepoint, p.x_advance) for i, p in zip(b.glyph_infos, b.glyph_positions)])
        n += 1
        if out[0] != out[1]: bad.append(s)
    return not bad, f"{n} lines identical to Geist with calt on", bad


def scrambled(n, seed):
    """Messages glued together and damaged the way typing damages them."""
    rnd = random.Random(seed); pool = said(4000); pool += negatives.held("prompts")[:1000] if (ROOT / "data/negative/prompts.txt").exists() else []
    glue = [" ", " and ", ", ", ". ", " (", ") ", "\u2014", " the ", " a ", " make ", " that ", "... ", " 3 ", "'s ", "\u2019 ", "  ", "\n"]
    for _ in range(n):
        s = "".join(rnd.choice(pool) + rnd.choice(glue) for _ in range(rnd.randint(1, 3)))
        if rnd.random() < .3: s = "".join(c.upper() if rnd.random() < .1 else c for c in s)
        if rnd.random() < .3: k = rnd.randrange(len(s)); s = s[:k] + rnd.choice("xq'- .,") + s[k + rnd.randint(0, 3):]
        if rnd.random() < .3: s = s[0].upper() + s[1:]
        yield s


def clean(part=0):
    """Whatever is typed, only letters come out: no helper glyphs in any mode."""
    R, bad, n = reader(), [], 700
    for s in scrambled(n, 100 + part):
        for ss in ({}, {"ss12": True}, {"ss13": True}):
            g = R.read(s, mark="", **ss)
            if ss.get("ss13"):
                g = re.sub(r"<(note|ul)[^>]*>", "", g)                      # notes and underlines belong there
                if g.replace("<.notdef>", "") != "".join(c for c in s if R.known(c)): bad.append(f"notes changed the letters of {s!r}")
            if "<" in g.replace("<.notdef>", "").replace("<", "<", s.count("<")) and "<" not in s: bad.append(f"{ss} {s!r} -> {g!r}")
        if R.read(s, mark="", ss12=True) != R.read(s, mark=""): bad.append(f"ss12 reads differently: {s!r}")
    return not bad, f"{n} scrambled prompts in 3 modes", bad


def parity(part=0):
    """The font draws exactly what the network in build/net.py says, letter for letter."""
    terms, vocab, net = model(); R = reader(); bad, n, found = [], 0, 0
    for s in scrambled(700, 200 + part):
        if not all(R.known(c) for c in s): continue
        want, got = draw(net, vocab, terms, s), R.read(s); n += 1; found += want.count("[")
        if want != got: bad.append(f"{s}\n     net  {want}\n     font {got}")
    return not bad, f"{n - len(bad)}/{n} texts the same as the network, {found} terms in them", bad


def sensitivity():
    """Changing confidence should change the score threshold and nothing else."""
    terms, vocab, net = model()
    R, base, bad = reader(), net.n["need"], []
    changes = {}
    for tag, shift in SENSITIVITY.items():
        changes[tag] = 0
        net.n["need"] = base + shift
        for text in said(400, 13):
            if not all(R.known(c) for c in text): continue
            got = R.read(text, **{tag: True})
            changes[tag] += got != R.read(text)
            if got != draw(net, vocab, terms, text): bad.append(f"{tag} {text} -> {got}")
            if R.read(text, calt=False, **{tag: True}) != R.read(text, calt=False):
                bad.append(f"{tag} should be inactive with calt off: {text}")
    return not bad and all(changes.values()), f"changes from default: {changes}", bad


def people(name):
    """Whole requests by people who describe what they want; data/real/."""
    R, names = reader(), written(real.TERMS)
    c = real.score(name, lambda s: [names[g] for g in spans(R.read(s).lower())]); return True, f"{c['requests']} requests: {real.line(c)}", []


def sealed(name):
    """Requests by authors who saw nothing of this project. Score them once, when nothing will change any more, then move them to data/real/."""
    return people(f"../sealed/{name}")


def phrases():
    """Descriptions alone, in the sentence their term usually sits in. This set has been used for model selection."""
    terms = {t.name: t for t in real.TERMS}; R, names = reader(), written(real.TERMS); hit = other = n = 0
    for line in (ROOT / "data/blind.tsv").read_text().splitlines():
        t, p = line.split("\t"); got = [names[g] for g in spans(R.read(terms[t].carrier.replace("___", p)).lower())]; n += 1; hit += t in got; other += bool(got) and t not in got
    return True, f"{n} development descriptions: {hit / n:.1%} right term, {other / n:.1%} another term, {1 - (hit + other) / n:.1%} left alone", []


def exam():
    """Whole requests by an author who never saw the training messages. This set has been used for model selection."""
    R, names = reader(), written(real.TERMS); hit = other = n = 0
    for line in (ROOT / "data/exam.tsv").read_text().splitlines():
        t, text = line.split("\t"); got = [names[g] for g in spans(R.read(text).lower())]; n += 1; hit += t in got; other += bool(got) and t not in got
    return True, f"{n} development requests: {hit / n:.1%} right term, {other / n:.1%} another term, {1 - (hit + other) / n:.1%} left alone", []


def alarms(name):
    """Text that asks for nothing. The ready-made prompts are full of instructions, so more in them looks like a wish."""
    R = reader(); text = [s for s in negatives.held(name) if "[" not in s]; words = sum(len(s.split()) for s in text)
    n = sum(len(spans(R.read(s))) for s in text)
    return n / words < (.005 if name == "prompts" else .003), f"{name}: {n} replacements in {words:,} ordinary words = {n / words * 1000:.2f} per 1,000", []


def speed():
    R = reader(); text = " ".join(negatives.held("prompts")).split(); out = []
    for n in (50, 200, 1000):
        s = " ".join(text[:n]); best = {}
        for calt in (True, False):
            times = []
            for _ in range(5): t = time.perf_counter(); R.shape(s, calt=calt); times.append(time.perf_counter() - t)
            best[calt] = min(times) * 1000
        out.append((n, best[True]))
    return out[1][1] < 16, "; ".join(f"{n} words {ms:.1f} ms" for n, ms in out), []


CHECKS = {f.__name__: (f, ()) for f in (notes, sentences, off, untouched, sensitivity, phrases, exam)} | {f"{f.__name__}_{i}": (f, (i,)) for f in (clean, parity) for i in range(3)} | \
         {f"alarms_{n}": (alarms, (n,)) for n in ("prompts", "web", "brown")} | {f"people_{f.stem}": (people, (f.stem,)) for f in sorted((ROOT / "data/real").glob("*.tsv")) if f.stem != "alias"} | {f"sealed_{f.stem}": (sealed, (f.stem,)) for f in sorted((ROOT / "data/sealed").glob("*.tsv"))}

if __name__ == "__main__":
    start = time.time(); picked = sys.argv[1:] or [n for n in [*CHECKS, "speed"] if n[:6] != "sealed"]; failed = 0        # those only when nothing will be tuned any more
    if not sys.argv[1:] and not (ROOT / "data/negative").is_dir():
        print("External corpora absent. Skipping corpus checks and timings.")
        picked = [name for name in picked if name not in ("off", "untouched", "speed") and not name.startswith("alarms_")]
    def show(name, result):
        global failed
        ok, line, bad = result; failed += not ok; print(f"{'ok  ' if ok else 'FAIL'} {name:15} {line}", flush=True)
        for b in bad[:6]: print("    ", b)
    with ProcessPoolExecutor(4) as ex:
        jobs = {ex.submit(CHECKS[n][0], *CHECKS[n][1]): n for n in picked if n in CHECKS}
        for j in as_completed(jobs): show(jobs[j], j.result())
    if "speed" in picked: show("speed", speed())                         # alone, so the timing means something
    print(f"{time.time() - start:.0f}s, {failed} failed"); sys.exit(bool(failed))
