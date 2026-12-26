"""Open the single-file demo offline and check notes, dictionary and downloads."""
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from build.site import DIST, SITE



def check(browser, output):
    ctx = browser.new_context(offline=True, reduced_motion="reduce")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None)
    page.goto((DIST / "JargonSans.html").as_uri())
    try:
        page.wait_for_selector("#text[data-ready]", timeout=15000)
    except Exception:
        print(errors)
        raise
    page.wait_for_selector("#words button")
    assert page.evaluate("async () => (await document.fonts.load('500 44px Geist')).length") == 1
    assert not page.locator("#copy,#review,#weight,#sensitivity,[name=mode],video").count()
    assert page.text_content("#notes b") == "toast"
    terms = json.loads((SITE / "data.json").read_text())["terms"]
    page.set_viewport_size({"width": 320, "height": 680})
    for selector in ("#chips button", "#words button"):
        buttons = page.locator(selector)
        assert buttons.count() == 6
        for button in buttons.all():
            button.click()
            original = button.get_attribute("title")
            expected = next(t["name"] for t in terms if t["say"] == original)
            assert original == page.input_value("#text") == page.text_content("#typed")
            assert page.text_content("#notes b") == expected == page.text_content("#found b")
            assert page.eval_on_selector("#notes", "el => el.scrollWidth <= el.clientWidth + 1")
    text = "👩‍💻\tBug #42 — café e\u0301, 中文, नमस्ते, العربية\n\nWait until I stop typing. Let me jump again in midair."
    page.fill("#text", text)
    assert page.input_value("#text") == text == page.text_content("#typed")
    assert page.locator("#notes b").all_text_contents() == ["debounce", "double jump"]
    page.click("#clear")
    assert page.input_value("#text") == "" and not page.locator("#notes b").count()
    for topic in ("backend", "ui", "ai", "data", "media", "game", "craft", "all"):
        page.click(f"label:has(#pack-{topic})")
        before = page.locator("#words b").all_text_contents()
        assert len(before) == 6 and page.is_visible("#more")
        page.click("#shuffle")
        assert not set(before).intersection(page.locator("#words b").all_text_contents())
        page.click("#more")
        assert page.locator("#words button").count() == sum(t["pack"] == topic or topic == "all" for t in terms)
        page.click("#more")
    page.fill("#search", "unmatchedZZZ")
    assert page.is_disabled("#shuffle") and not page.is_visible("#more")
    page.fill("#search", "corner")
    page.click("#shuffle")
    assert page.input_value("#search") == "corner"
    assert page.evaluate("!localStorage.getItem('jargon')")
    for name in ("JargonSans.ttf", "JargonSans.woff2", "OFL.txt"):
        with page.expect_download() as d:
            page.click(f'[data-file="{name}"]')
        d.value.save_as(output / name)
        assert (output / name).read_bytes() == (SITE / name).read_bytes()
    assert not errors, errors
    print(browser.browser_type.name, browser.version, "offline font, dictionary, Unicode, notes, shuffle and downloads OK")


if __name__ == "__main__":
    with sync_playwright() as p, tempfile.TemporaryDirectory() as temp:
        for engine in (p.chromium, p.firefox):
            b = engine.launch()
            check(b, Path(temp))
            b.close()
