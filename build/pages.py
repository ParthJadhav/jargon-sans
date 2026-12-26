"""Prepare the static site as a Cloudflare Pages direct-upload archive."""
from zipfile import ZIP_DEFLATED, ZipFile

from .site import DIST, SITE

ASSETS = (
    "index.html", "poster.png", "demo.mp4", "OFL.txt", "JargonSans.ttf",
    "JargonSans.woff2", "Geist.woff2", "reader.woff", "data.json", "letters.json",
    "hb/LICENSE.txt", "hb/index.mjs", "hb/harfbuzz.js", "hb/harfbuzz.wasm",
)


def main():
    target = DIST / "JargonSans-Pages.zip"
    for name in ASSETS:
        if (SITE / name).stat().st_size > 25 * 1024 * 1024:
            raise ValueError(f"{name} exceeds the Pages file size limit")
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=5) as package:
        for name in ASSETS:
            package.write(SITE / name, name)
    with ZipFile(target) as package:
        bad = package.testzip()
        if bad:
            raise ValueError(f"Corrupt archive entry {bad}")
    print(f"Verified {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
