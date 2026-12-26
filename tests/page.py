"""Open site/ in real browsers: does it load, annotate and draw like the font does? usage: python -m tests.page [out dir]

Three parts run side by side: the shapers, the page in Chromium, the page in Firefox."""
import json, random, subprocess, sys, threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
import uharfbuzz as hb
from tools import negatives
from tests.run import ROOT, NAMES, said as messages
from tools.shape import Reader

class Quiet(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm", ".woff2": "font/woff2"}
    def log_message(self, *a): pass

PARTS = ("shapers", "chromium", "firefox")
if len(sys.argv) < 3:
    jobs = [subprocess.Popen([sys.executable, "-m", "tests.page", sys.argv[1] if len(sys.argv) > 1 else "", part]) for part in PARTS]; failed = sum(j.wait() != 0 for j in jobs)
    print("FAIL" if failed else "ok"); sys.exit(bool(failed))
part = sys.argv[2]
server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(ROOT / "site"))); threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/"; out = sys.argv[1]; R = Reader(ROOT / "dist/JargonSans-Variable.ttf", NAMES); bad = 0
says = messages(150, 9)

def advance(text, **features):
    b = hb.Buffer(); b.add_str(text); b.guess_segment_properties(); hb.shape(R.font, b, features); return sum(q.x_advance for q in b.glyph_positions) / 10

# Shapers allow a text only so much work and leave it plain beyond that, so ask them all. heavy.txt has the sentences that cost the most.
rnd = random.Random(5); lines = [s for s in messages(300, 5) if s.isascii()] + [s[:200] for s in rnd.sample(negatives.held("prompts") if (ROOT / "data/negative/prompts.txt").exists() else messages(1000, 6), 300) if s.isascii()]
lines += [s[:rnd.randint(2, len(s))] for s in lines if len(s) > 2] + (ROOT / "tests/heavy.txt").read_text().splitlines()
lines = [" ".join(s.split()) + tail for s in lines for tail in ("", " ")]; bare = f"<!DOCTYPE html><style>@font-face{{font-family:J;src:url({url}JargonSans.woff2);font-weight:100 900}}#m{{font:100px J;white-space:pre;position:absolute;text-rendering:geometricPrecision}}</style><span id=m>x</span>"
with sync_playwright() as p:
    for name, engine, args in (("chromium", "HarfBuzz", []), ("chromium", "HarfRust", ["--enable-features=HarfRustShaping"]), ("firefox", "HarfBuzz", [])) if part == "shapers" else ():
        b = getattr(p, name).launch(args=args); pg = b.new_page(); pg.goto(url + "OFL.txt"); pg.set_content(bare); pg.evaluate("document.fonts.load('100px J')"); drawn = sum(any(NAMES[g.codepoint].startswith("note.") for g in R.shape(s).glyph_infos) for s in lines)
        got = pg.evaluate("ss => { const m = document.getElementById('m'); return ss.map(s => { m.textContent = s; return m.getBoundingClientRect().width }) }", lines)
        off = [s for s, w in zip(lines, got) if abs(w - advance(s)) > .6]; bad += len(off); print(f"{name} with {engine}: {len(lines) - len(off)}/{len(lines)} texts as wide as they should be, {drawn} of them with a term", off[:3])
        # Lines must break around the terms. Chrome reads the lines of a paragraph on their own, so now and then one sticks out.
        pairs = [f"{x} {y}" for x, y in zip(messages(120, 1), messages(120, 2))]; out_of = pg.evaluate("""([texts, widths]) => { const p = document.createElement('p'); p.style = 'font:24px/1.5 J;margin:0'; document.body.append(p); let n = 0;
            for (const w of widths) for (const s of texts) { p.style.width = w + 'px'; p.textContent = s; n += p.scrollWidth > w + 1 } return n }""", [pairs, [420, 600, 900]]); bad += out_of > 3.6 * len(pairs) * .05; print(f"{name} with {engine}: {out_of} of {3 * len(pairs)} boxes with a line that sticks out"); b.close()
    for name in [part] if part != "shapers" else []:
        b = getattr(p, name).launch(); ctx = b.new_context(viewport={"width": 1280, "height": 900}); pg = ctx.new_page(); logs = []
        pg.on("console", lambda m: "microtasks" in m.text or logs.append(m.text)); pg.on("pageerror", lambda e: logs.append("ERROR " + str(e)))   # Firefox says "microtasks" about any module page
        pg.goto(url); pg.wait_for_selector("#text[data-ready]", timeout=30000); pg.wait_for_timeout(400)
        blue = lambda: pg.evaluate("""async png => { const i = new Image; i.src = "data:image/png;base64," + png; await i.decode(); const c = new OffscreenCanvas(i.width, i.height).getContext("2d"); c.drawImage(i, 0, 0);
            const d = c.getImageData(0, 0, i.width, i.height).data; let n = 0; for (let k = 0; k < d.length; k += 4) n += d[k] < 60 && d[k + 2] > 220; return n }""", __import__("base64").b64encode(pg.locator(".editor").screenshot(caret="hide")).decode())
        count = blue()
        print(name, "blue annotation pixels:", count)
        bad += count < 100
        # No script may silently change input while playing an example.
        pg.click("#chips button:nth-child(3)")
        pg.fill("#text", "My own words.")
        pg.wait_for_timeout(720)
        bad += pg.input_value("#text") != "My own words."
        same = keys = 0                                   # after every key: the same picture as pasting the text so far
        for said in ("add a little message in the corner that goes away", "make the search wait until i stop typing, then clean this up", "fix the thing where the page jumps around when images load"):
            shots = []; pg.fill("#text", ""); pg.click("#text")
            for i, ch in enumerate(said): pg.keyboard.type(ch); shots.append(pg.locator(".editor").screenshot(caret="hide"))
            for i in range(len(said)):
                pg.fill("#text", ""); pg.fill("#text", said[:i + 1]); keys += 1; same += pg.locator(".editor").screenshot(caret="hide") == shots[i]
        print(name, f"typing matches pasting after {same}/{keys} keys"); bad += same < keys
        wide = {w: 0 for w in (360, 720, 1280)}
        if out: pg.screenshot(path=f"{out}/{name}-top.png"); pg.screenshot(path=f"{out}/{name}-full.png", full_page=True)
        if name == "chromium":
            wrong = []
            terms = json.loads((ROOT / "site/data.json").read_text())["terms"]
            for s in says:
                pg.fill("#text", s)
                got = pg.locator("#notes b").all_text_contents()
                want = [terms[int(g[5:])]["name"] for line in s.splitlines() for glyph in R.shape(line).glyph_infos
                        if (g := NAMES[glyph.codepoint]).startswith("note.")]
                if got != want or pg.input_value("#text") != s: wrong.append((s, got, want))
            print(f"notes agree with the font on {len(says)-len(wrong)}/{len(says)}", wrong[:2]); bad += len(wrong)
            data = json.loads((ROOT / "site/data.json").read_text()); lost = []
            for t in data["terms"]:
                pg.fill("#text", t["say"]); found = pg.locator("#found b").all_text_contents()
                if t["name"] not in found: lost.append((t["name"], found))
            print(f"meaning shown for {len(data['terms']) - len(lost)}/{len(data['terms'])} dictionary terms", lost[:4]); bad += len(lost)
        pg.fill("#search", "corner"); hits = pg.locator("#words li").count(); pg.fill("#search", ""); pg.click("#more"); every = pg.locator("#words li").count()
        for w in wide: pg.set_viewport_size({"width": w, "height": 900}); wide[w] = pg.evaluate("document.documentElement.scrollWidth") - w
        print(name, b.version, "| search 'corner':", hits, "| all:", every, "| sideways overflow:", wide, "| console:", logs); bad += any(v > 0 for v in wide.values()) + bool(logs)
        if out:
            pg.set_viewport_size({"width": 390, "height": 844}); pg.reload(); pg.wait_for_selector("#text[data-ready]"); pg.wait_for_timeout(300); pg.evaluate("scrollTo(0, 0)"); pg.wait_for_timeout(100); pg.screenshot(path=f"{out}/{name}-phone.png")
            pg.emulate_media(color_scheme="dark"); pg.set_viewport_size({"width": 1280, "height": 900}); pg.fill("#text", says[0]); pg.click("text=Clear"); pg.fill("#text", "add a little message in the corner that goes away"); pg.wait_for_timeout(200); pg.screenshot(path=f"{out}/{name}-dark.png")
            pg.emulate_media(color_scheme="light"); pg.wait_for_timeout(200); pg.screenshot(path=f"{out}/{name}-notes.png")
        b.close()
sys.exit(bool(bad))
