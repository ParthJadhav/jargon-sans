"""Package the playground, dictionary, fonts and licenses as a single offline HTML file.

Run python -m build.offline after python -m build.site. No installation or
local HTTP server is needed to open the result.
"""
import base64
import gzip
import json
import re

from .site import DIST, SITE


def encoded(path, compress=False):
    raw = (SITE / path).read_bytes()
    if compress:
        raw = gzip.compress(raw, compresslevel=5, mtime=0)
    return base64.b64encode(raw).decode("ascii")


def main():
    html = (SITE / "index.html").read_text()
    html = re.sub(r'<section class="band online"[^>]*>.*?</section>', "", html, flags=re.S)
    html = html.replace('<a href="#demo" class="online">Demo</a>', '')
    html = re.sub(r'<link rel="preload"[^>]+>', "", html)
    html = html.replace("url(JargonSans.woff2)", f"url(data:font/woff2;base64,{encoded('JargonSans.woff2')})")
    # Load the bundled ES module without a file:// import or a WASM request.
    loader = (SITE / "hb/harfbuzz.js").read_text().removesuffix("\n").removesuffix("export default createHarfBuzz;")
    hb = (SITE / "hb/index.mjs").read_text().replace('import createHarfBuzz from "./harfbuzz.js";', loader)
    hb = hb.replace("init(await createHarfBuzz());", 'init(await createHarfBuzz({wasmBinary: bytes("' + encoded("hb/harfbuzz.wasm") + '"), locateFile: name => name}));')
    hb = hb.replace("export { AxisFlags,", "return { AxisFlags,")
    if "export default" in hb or "return { AxisFlags," not in hb or "wasmBinary: bytes" not in hb:
        raise ValueError("The HarfBuzz bindings have changed")
    data = {name: json.loads((SITE / name).read_text()) for name in ("letters.json", "data.json")}
    inline = r"""
const bytes = str => Uint8Array.from(atob(str), c => c.charCodeAt(0));
const localData = %s;
const readJSON = name => Promise.resolve(localData[name]);
async function loadHB() {
%s
}
async function fonts() {
  const stream = new Blob([bytes("%s")]).stream().pipeThrough(new DecompressionStream("gzip"));
  const files = {
    "JargonSans.ttf": await new Response(stream).blob(),
    "JargonSans.woff2": new Blob([bytes(document.querySelector("style").textContent.match(/data:font\/woff2;base64,([^)]+)/)[1])], {type:"font/woff2"}),
    "OFL.txt": new Blob([bytes("%s")], {type:"text/plain"})
  };
  for (const link of document.querySelectorAll("[data-file]")) {
    link.href = URL.createObjectURL(files[link.dataset.file]);
    link.download = link.dataset.file;
  }
}
fonts();
""" % (json.dumps(data, separators=(",", ":")).replace("<", r"\u003c"), hb, encoded("JargonSans.ttf", True), encoded("OFL.txt"))
    html = html.replace('import("./hb/index.mjs")', "loadHB()")
    for name in data:
        html = html.replace(f'asset("{name}").then(r => r.json())', f'readJSON("{name}")')
    html = html.replace("await (await asset(url)).arrayBuffer()", f'bytes("{encoded("reader.woff")}").buffer')
    license_text = (SITE / "hb/LICENSE.txt").read_text() + "\n" + (SITE / "OFL.txt").read_text()
    html = html.replace('<script type="module">', '<!--\n' + license_text + '\n-->\n<script type="module">\n' + inline)
    out = DIST / "JargonSans.html"
    out.write_text(html)
    print(f"{out.name} {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
