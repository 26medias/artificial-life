"""Exercise the browser networks and matched trajectory controls."""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8703/vision.html"
out = Path("runs/vision")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = browser.new_page(viewport={"width": 1350, "height": 1000})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    expect.set_options(timeout=18000)
    page.goto(url, wait_until="networkidle")
    expect(page.locator("#bench")).to_be_visible()
    expected = page.locator("#snapshot").inner_text()
    value = page.locator("#history").inner_text()
    print("Approach", value, expected)
    assert float(value[:-1]) > 50
    expect(page.locator("#touch")).to_have_text("At 3.50 ticks")
    page.screenshot(path=out / "desktop.png", full_page=True)
    for name in ["retreat", "miss"]:
        page.locator(f'[data-path="{name}"]').click()
        expect(page.locator("#snapshot")).to_have_text(expected)
        expect(page.locator("#history")).not_to_have_text(value)
        expect(page.locator("#touch")).to_have_text("None in 5 ticks")
        print(name, page.locator("#history").inner_text(), expected)
    page.locator("#clock").press("Home")
    expect(page.locator("#when")).to_have_text("−3")
    page.locator("#clock").press("End")
    expect(page.locator("#when")).to_have_text("+5")
    page.locator("#surround").select_option("screen")
    page.locator("#angle").press("Home")
    page.locator('[data-path="small"]').click()
    expect(page.locator("#speed")).to_be_disabled()
    expect(page.locator("#touch")).to_have_text("At 4.75 ticks")
    same = [
        page.locator(k).inner_text() for k in ("#history", "#snapshot", "#observed")
    ]
    page.locator('[data-path="large"]').click()
    expect(page.locator("#touch")).to_contain_text("5.28")
    assert same == [
        page.locator(k).inner_text() for k in ("#history", "#snapshot", "#observed")
    ]
    page.locator("#reset").click()
    expect(page.locator("#history")).to_have_text(value)
    for w in [1024, 845, 760, 420, 390, 320]:
        page.set_viewport_size({"width": w, "height": 870})
        page.locator("#surround").select_option("clutter")
        page.locator("#speed").press("ArrowLeft")
        page.screenshot(path=out / f"width-{w}.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth") <= w, w
        page.locator("#reset").click()
    assert not errors, errors
    print("Verified motion, identical images, scaling and reflow")
    browser.close()
