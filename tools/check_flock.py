"""Exercise the live group, a split comparison, the eye, and keyboard input."""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8740/flock.html"
OUT = Path("runs/flock-check")
OUT.mkdir(parents=True, exist_ok=True)


def check(page):
    at = page.locator
    failures = []
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    page.goto(URL + "?seed=1&paused=1", wait_until="networkidle")
    expect(at("#experiment")).to_be_visible()
    expect(at("#play")).to_have_text("Play")
    at("#compare").click()
    expect(at("#test")).to_be_visible()
    at("#moment").press("End")
    expect(at("#count0")).to_have_text("96 of 96 together")
    expect(at("#count1")).to_have_text("0 of 96 together")
    page.screenshot(path=OUT / "comparison.png")
    at("#moment").press("Home")
    assert page.evaluate(
        """document.querySelector('#with').toDataURL()===document.querySelector('#without').toDataURL()"""
    )
    at("#run").click()
    page.wait_for_function("document.querySelector('#moment').valueAsNumber>8")
    at("#run").click()
    page.keyboard.press("Escape")
    at("#play").click()
    expect(at("#result")).to_have_text("Moving as a flock")
    at("#play").click()
    page.screenshot(path=OUT / "live.png")
    at("#eye").click()
    expect(at("#eye")).to_have_attribute("aria-pressed", "true")
    page.screenshot(path=OUT / "eye.png")
    at("#hide").click()
    expect(at("#result")).to_contain_text("invisible")
    at("#hide").click()
    at("#scatter").click()
    expect(at("#result")).to_contain_text("turned")
    at("#school").press("ArrowDown")
    at("#school").press("Enter")
    expect(at("#recall")).to_be_visible()
    at("#recall").click()
    at("#school").click(position={"x": 120, "y": 180})
    expect(at("#recall")).to_be_visible()
    page.screenshot(path=OUT / "tag.png")
    for p in ("capture", "starve", "both"):
        at(f'[data-policy="{p}"]').click()
        expect(at("#recall")).to_be_hidden()
        expect(at(f'[data-policy="{p}"]')).to_have_attribute("aria-pressed", "true")
    at("#more").click()
    at("#world").fill("1234")
    at("#brain").select_option("175107")
    at("#vision").select_option("scramble")
    at("#configure button").click()
    expect(at("#hide")).to_contain_text("Restore sight")
    page.reload(wait_until="networkidle")
    expect(at("#hide")).to_contain_text("Restore sight")
    at("#more").click()
    expect(at("#world")).to_have_value("1234")
    expect(at("#brain")).to_have_value("175107")
    page.keyboard.press("Escape")
    at("#research summary").click()
    for w in (1390, 1120, 1024, 930, 852, 850, 768, 540, 390, 360, 320):
        page.set_viewport_size({"width": w, "height": 845})
        page.wait_for_timeout(60)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        assert at("#school").evaluate(
            "c=>c.clientWidth>=280&&c.clientHeight===c.clientWidth"
        )
        at("#compare").click()
        at("#moment").press("End")
        assert at("#test").evaluate("d=>d.scrollWidth<=d.clientWidth"), w
        if w == 390:
            page.screenshot(path=OUT / "mobile.png")
        at("#test .close").click()
    assert not failures, failures
    print("Live flock, eye, pressure, hunter, split states and layout passed", URL)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        expect.set_options(timeout=18000)
        check(browser.new_page(viewport={"width": 1340, "height": 860}))
        browser.close()
