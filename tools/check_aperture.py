"""Exercise the trained and manually chosen views in a real browser."""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8703/aperture.html"
out = Path("runs/aperture-view")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = browser.new_page(viewport={"width": 1350, "height": 980})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    expect.set_options(timeout=18000)
    page.goto(url, wait_until="networkidle")
    expect(page.locator("#bench")).to_be_visible()
    expect(page.locator("#near-time")).to_have_text("4.75 ticks")
    expect(page.locator("#far-time")).to_have_text("5.28 ticks")

    def measure():
        near, far = [
            page.locator(f"#{k}-bars strong").all_text_contents()
            for k in ("near", "far")
        ]
        assert near[0] == far[0]
        return near, far

    early = measure()
    print("Trained choice", early)
    assert float(early[0][1][:-1]) > 90 and float(early[1][1][:-1]) < 20
    page.screenshot(path=out / "desktop.png", full_page=True)
    page.locator("#price").press("End")
    expect(page.locator("#effect")).to_contain_text("still match")
    assert measure()[0] == measure()[1]
    for k in range(9):
        button = page.locator(f'[data-action="{k}"]')
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#auto")).to_have_attribute("aria-pressed", "false")
        assert measure()[0][0] == early[0][0]
        if k == 1:
            assert measure() == early
    page.locator("#auto").click()
    assert measure()[0] == measure()[1]
    page.locator("#reset").click()
    page.locator('[data-mode="ordinary"]').click()
    ordinary = measure()
    print("Ordinary training", ordinary)
    assert ordinary != early and ordinary[0] == ordinary[1]
    page.locator("#reset").click()
    assert measure() == early
    page.locator("#angle").press("Home")
    assert measure() != early
    page.locator("#reset").click()
    for w in (1120, 960, 845, 768, 610, 560, 420, 390, 320):
        page.set_viewport_size({"width": w, "height": 870})
        page.screenshot(path=out / f"width-{w}.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth") <= w, w
    assert not errors, errors
    print(
        "Verified all positions, training conditions, angles, costs and narrow screens"
    )
    browser.close()
