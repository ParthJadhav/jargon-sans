"""Open the single-file demo offline and check prompt review and downloads."""
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from build.site import DIST, SITE
from tests.run import reader, said


def check(browser, output):
    ctx = browser.new_context(offline=True, reduced_motion="reduce")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None)
    page.add_init_script("""Object.defineProperty(navigator,'clipboard',{value:{
      writeText: async text => window.lastCopy = text
    }})""")
    page.goto((DIST / "JargonSans.html").as_uri())
    try:
        page.wait_for_selector("#copy:visible", timeout=15000)
    except Exception:
        print(errors)
        raise
    page.wait_for_selector("#words button")
    scores = json.loads((SITE / "data.json").read_text())["accuracy"]
    assert page.locator("#accuracy").is_visible() == bool(scores)
    if scores:
        for setting in ("Fewer", "More", "Balanced"):
            page.select_option("#sensitivity", label=setting)
            stats = scores[setting]
            assert page.inner_text("#sample").startswith(setting)
            expected = [stats["concepts"], stats["caught"] + stats["wrong term"]]
            for bar, total in zip(page.locator("#accuracy .bar").all(), expected, strict=True):
                assert bar.get_attribute("title") == f'{stats["caught"]} of {total}'
            assert f'{stats["plain changed"]} of {stats["plain"]} ordinary' in page.inner_text("#ordinary")
    assert page.evaluate("async () => (await document.fonts.load('500 44px \"Jargon Sans\"')).length") == 1
    # Compare both paths into the playground, including the context around a match.
    examples = [
        ("toast", "When someone copies the invite link, add a toast."),
        ("debounce", "The search box sends a request on every keystroke. Debounce it."),
        ("hallucination", "Our support bot keeps hallucinating. Link to the help article in each answer."),
        ("exponential backoff", "If the payment API times out, use exponential backoff."),
        ("coyote time", "Players keep missing jumps. Add coyote time."),
        ("sparkline", "Add a sparkline next to each stock price."),
        ("skeleton loader", "On the billing page, add a skeleton loader."),
        ("feature flag", "For the new checkout, add a feature flag."),
        ("autocomplete", "When I type a city name, add autocomplete."),
    ]
    assert page.text_content("#result") == examples[0][1]
    for selector, count in (("#chips button", 6), ("#words button", 9)):
        buttons = page.locator(selector)
        assert buttons.count() == count
        for i, (term, expected) in enumerate(examples[:count]):
            button = buttons.nth(i)
            button.click()
            assert page.input_value("#text") == button.get_attribute("title")
            assert page.text_content("#found b") == term
            assert page.text_content("#result") == expected
    page.set_viewport_size({"width": 320, "height": 680})
    for i, (term, _) in enumerate(examples):
        page.locator("#words button").nth(i).click()
        page.click('label:has(#mode-notes)')
        assert page.text_content("#typed") == page.input_value("#text")
        assert page.locator("#typed [data-term]").get_attribute("data-term") == term
        assert page.eval_on_selector("#typed", "el => el.scrollWidth <= el.clientWidth + 1")
    page.click('label:has(#mode-swap)')
    page.set_viewport_size({"width": 1280, "height": 900})
    plain = "👩‍💻\tBug #42 — café e\u0301, 中文, नमस्ते, العربية\n\n"
    first = "add a little message in the corner that goes away"
    phrase = first + ". " + first + "."
    text = plain + phrase + "\n" + plain
    page.fill("#text", text)
    page.click("#review summary")
    assert page.locator("#choices input").count() == 2
    for expected in ("add a toast. add a toast.", first + ". add a toast.", phrase):
        page.click("#copy")
        assert page.evaluate("window.lastCopy") == plain + expected + "\n" + plain, repr(page.evaluate("window.lastCopy"))
        assert page.text_content("#result") == page.evaluate("window.lastCopy")
        assert page.input_value("#text") == text
        if expected != phrase:
            page.locator("#choices input:checked").first.uncheck()
    page.fill("#text", "🙂 " + first + "! 👩‍💻")
    page.click("#copy")
    assert page.evaluate("window.lastCopy") == "🙂 add a toast! 👩‍💻"
    font = reader()
    for feature in ("ss14", "ss15"):
        def read(s):
            return font.read(s, mark="", **{feature: True})
        example = next(s for s in said(400, 13) if s.isascii() and read(s) != font.read(s, mark=""))
        page.fill("#text", example)
        page.select_option("#sensitivity", value=feature)
        page.click("#copy")
        assert page.evaluate("window.lastCopy") == read(example)
        assert feature in page.locator("#typed").evaluate("el => getComputedStyle(el).fontFeatureSettings")
    page.select_option("#sensitivity", value="")
    page.click('label:has(#mode-off)')
    assert page.locator("#copy").is_hidden() and page.locator("#review").is_hidden()
    page.click('label:has(#mode-swap)')
    page.fill("#text", first)
    page.evaluate("() => { navigator.clipboard.writeText = () => Promise.reject(new Error('blocked')); }")
    page.click("#copy")
    page.wait_for_function('getSelection().toString() === "add a toast"')
    page.click("#clear")
    assert page.locator("#review").is_hidden()
    for name in ("JargonSans.ttf", "JargonSans.woff2", "OFL.txt"):
        with page.expect_download() as d:
            page.click(f'[data-file="{name}"]')
        d.value.save_as(output / name)
        assert (output / name).read_bytes() == (SITE / name).read_bytes()
    assert not errors, errors
    print(browser.browser_type.name, browser.version, "offline font, dictionary, Unicode, selective copy and downloads OK")


if __name__ == "__main__":
    with sync_playwright() as p, tempfile.TemporaryDirectory() as temp:
        for engine in (p.chromium, p.firefox):
            b = engine.launch()
            check(b, Path(temp))
            b.close()
