"""Everything the page in site/ loads: fonts, the copy of the font it reads with, and the dictionary. usage: python -m build.site"""
import json, re, shutil
from hashlib import sha256
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from fontTools.ttLib import TTFont

from . import corpus
from .__main__ import DIST, ROOT, model
from .net import KINDS, SENSITIVITY, TOP, form

SITE = ROOT / "site"
SLANG = re.compile(r"\b(lol|lil|ppl|u|ur|r|bro|dude|thingy|thingie|gonna|wanna|gotta|kinda|sorta|idk|tbh|imo|btw|pls|plz|rn|ya|yo|omg|wtf|crap|damn|hell|stupid|dumb|killed?|cuz|smth|w/|etc)\b|\w*(?<!')\b(dont|cant|wont|doesnt|im|its a|isnt|didnt|thats)\b")
VAGUE = re.compile(r"\b(stuff|something|somehow|whatever|basically|literally|just|really)\b")
READER = ("cmap", "GDEF", "GSUB", "head", "hhea", "hmtx", "maxp")     # all HarfBuzz needs to say which word was drawn


def pick(jobs):
    """For each term, a message in plain words that the font reads as exactly that term."""
    from tests.run import reader, spans
    R = reader(); out = {}
    for name, forms, says in jobs:
        best, candidates = None, []
        for said in says:
            said = said.rstrip(".").strip(); n = len(said.split())
            if not 6 <= n <= 20 or SLANG.search(said.lower()) or not re.fullmatch(r"[A-Za-z0-9 ',\-.?]+", said): continue
            candidates.append((abs(n - 11) + 2 * said.count(",") + 3 * len(VAGUE.findall(said.lower())), said))
        # The words remaining outside a term only add to the score.
        for cost, said in sorted(candidates, key=lambda item: item[0]):
            if best and cost >= best[0]: break
            # Check the exact sentence visitors will load, including punctuation.
            sentence = re.sub(r"\bi\b", "I", said[:1].upper() + said[1:])
            sentence = re.sub(r"\b(ai|api|sql|css|html|gps|url|pdf|json|csv|ui|ux|ram|http|https)\b",
                              lambda m: m.group().upper(), sentence, flags=re.I)
            if not sentence.endswith("?"):
                sentence += "?" if re.match(r"^(Who|Why|How|Where|What|Can|Could|Would|Is|Are|Do (?:we|you|I)|Does)\b", sentence) else "."
            rendered = R.read(sentence)
            got = spans(rendered.lower())
            if len(got) != 1 or got[0] not in forms:
                sentence = said
                rendered = R.read(sentence)
                got = spans(rendered.lower())
            if len(got) != 1 or got[0] not in forms: continue
            rest = len(re.sub(r"\[.*?\]", "", rendered).split())                    # better if little is left around the term
            score = cost + rest
            if best is None or score < best[0]: best = (score, sentence)
        out[name] = best and best[1]
    return out


def main():
    terms, vocab, net = model(); says = defaultdict(list)
    # Keep the public examples consistent on machines with the training corpus.
    says.update({n: [s] for n, s in json.loads((ROOT / "data/dictionary.json").read_text()).items()})
    missing = {t.name for t in terms} - says.keys()
    if missing:
        for t, text, *_ in corpus.read(sorted((ROOT / "data/written").glob("gemma*.tsv"))):
            if t in missing: says[t].append(text)
    jobs = [(t.name, {form(t, k).lower() for k in KINDS}, says[t.name]) for t in terms]; say = {}
    with ProcessPoolExecutor(4) as ex:
        for part in ex.map(pick, [jobs[i::12] for i in range(12)]): say |= part
    print("terms with a working example:", sum(map(bool, say.values())), "of", len(terms), "| without:", [n for n, s in say.items() if not s])

    if not all(say.values()): raise ValueError("Every dictionary term needs a working example")

    # Keep glyph IDs identical to the download. Note glyphs identify terms
    # directly, and underline glyphs mark the source clusters they cover.
    font = TTFont(DIST / "JargonSans-Variable.ttf", recalcTimestamp=False)
    names = json.loads((DIST / "glyphs.json").read_text())
    letters = {i: int(name[5:]) if name.startswith("note.") else -1
               for i, name in enumerate(names) if name.startswith(("note.", "ul.")) and not name.endswith(".ink")}
    for tag in list(font.keys()):
        if tag not in READER and tag != "GlyphOrder": del font[tag]
    font.flavor = "woff"; font.save(SITE / "reader.woff")

    # One real score, for "how it works".
    said, at = "show a confirmation that fades away", [t.name for t in terms].index("toast")
    ids = [w for w, *_ in vocab.read(said)]; (_, _, _, best, total), sure = net.read(ids)[0], net.spans(ids)[0][3]; start = int(net.n["bias"][at] + net.n["sure"][sure])
    points = [[said[i:j], int(net.n["weight"][w, at])] for w, i, j in vocab.read(said)]; assert best == at and total == min(TOP, start + sum(p for _, p in points)), "the sum on the page has to be true"
    # Never show scores for a different model after a rebuild.
    report = DIST / "accuracy.json"
    results = json.loads(report.read_text()) if report.exists() else {}
    digest = sha256((DIST / "reader.ttf").read_bytes()).hexdigest()
    (SITE / "data.json").write_text(json.dumps({
        "accuracy": results.get("scores") if results.get("font_sha256") == digest else None,
        "terms": [{"name": t.name, "plural": t.plural, "action": form(t, "do"), "ongoing": form(t, "ongoing"), "meaning": t.meaning, "pack": t.pack, "say": say[t.name]} for t in terms],
        "score": {"sensitivity": SENSITIVITY, "said": said, "words": points, "start": start, "need": int(net.n["need"])}}, separators=(",", ":")))
    (SITE / "letters.json").write_text(json.dumps(letters, separators=(",", ":"), ensure_ascii=False))
    # The interface needs only Geist outlines. Avoid loading all the GSUB
    # tables twice before the visitor can type.
    ui = TTFont(ROOT / "sources/Geist-Variable.ttf", recalcTimestamp=False)
    ui.flavor = "woff2"
    ui.save(SITE / "Geist.woff2")
    page = SITE / "index.html"
    html = page.read_text()
    for kind in ("woff2", "ttf"):
        font_path = SITE / f"JargonSans.{kind}"
        shutil.copy(DIST / f"JargonSans-Variable.{kind}", font_path)
        html = re.sub(rf"{kind.upper()}, [\d.]+ MB", f"{kind.upper()}, {font_path.stat().st_size / 1e6:.1f} MB", html)
    page.write_text(html)
    shutil.copy(ROOT / "sources/OFL.txt", SITE / "OFL.txt")
    package = ROOT / "npm"
    if package.is_dir():
        for asset in ("OFL.txt", "JargonSans.woff2"):
            shutil.copy(SITE / asset, package / asset)
    print(points, *(f"{f.name} {f.stat().st_size // 1024} KB" for f in sorted(SITE.iterdir()) if f.is_file()))


if __name__ == "__main__": main()
