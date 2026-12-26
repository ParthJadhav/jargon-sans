"""Bundle the tested standalone playground, fonts, data and license notices."""
import json
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

from .site import DIST, ROOT, SITE


INTRO = """Jargon Sans

Extract this folder and open JargonSans.html in Chromium or Firefox.
Everything runs offline. No installation is needed to try it.

Try typing "Wait until I stop typing." The word "debounce" should
appear above your words. Search the dictionary or shuffle a topic,
then select a term to try its example.

The font works on English descriptions. It can guess wrong.
Install JargonSans-Variable.ttf in apps with contextual alternates.
Use JargonSans-Variable.woff2 for websites. Keep letter spacing at zero
and set line height to about twice the type size for the notes.
Normal copy preserves your input.

See terms.json for the dictionary, OFL.txt for the font license and
harfbuzzjs-LICENSE.txt for the embedded HarfBuzz bindings.
"""


def main():
    fonts = [DIST / f"JargonSans-Variable.{kind}" for kind in ("ttf", "woff2")]
    for font in fonts:
        if font.read_bytes() != (SITE / ("JargonSans" + font.suffix)).read_bytes():
            raise ValueError("Rebuild the site and offline playground for this font")
    html = DIST / "JargonSans.html"
    if any(p.stat().st_mtime_ns > html.stat().st_mtime_ns for p in SITE.rglob("*") if p.is_file()):
        raise ValueError("Rebuild and test the offline playground after changing the site")
    files = {p.name: p for p in [*fonts, html, DIST / "terms.json", ROOT / "sources/OFL.txt"]}
    files["harfbuzzjs-LICENSE.txt"] = SITE / "hb/LICENSE.txt"
    intro = INTRO
    metrics = json.loads((SITE / "data.json").read_text())["accuracy"]
    if metrics:
        report = DIST / "accuracy.json"
        data = json.loads(report.read_text())
        if data["font_sha256"] != sha256((DIST / "reader.ttf").read_bytes()).hexdigest() or data["scores"] != metrics:
            raise ValueError("The evaluation report does not match this build")
        files[report.name] = report
        intro += "\nThe internal reader's accuracy.json covers held-out AI-written requests.\n"
    target = DIST / "JargonSans.zip"
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        archive.writestr("JargonSans/START HERE.txt", intro)
        for name, path in files.items():
            archive.write(path, "JargonSans/" + name)
    with ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt archive entry {bad}")
    print(f"Verified {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
