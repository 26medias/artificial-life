"""Exercise the published route archive, controls, layout and deep links."""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8703/routes.html"
out = Path("runs/routes-browser")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = browser.new_page(viewport={"width": 1340, "height": 1040})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(22000)
    expect.set_options(timeout=22000)
    page.goto(url, wait_until="networkidle")
    at = page.locator
    expect(at("#notice")).to_be_hidden()
    expect(at("#clock")).to_have_text("Move 1 of 6")
    expect(at("#world")).to_have_value("9")
    expect(at("#results [data-value=plan] strong")).to_have_text("Move 3")
    expect(at("#scores .taken")).to_contain_text("M4")
    expect(at("#match")).to_contain_text("site 17")
    assert at("#memoryMap polygon").count() == 3
    page.screenshot(path=out / "plane.png", full_page=True)
    at("#need button").last.click()
    expect(at("#results [data-value=plan] strong")).to_have_text("Move 2")
    at("#moves button").nth(1).click()
    expect(at("#summary")).to_contain_text("brings nutrient B")
    at("#moves button").first.click()
    at("#need button").first.click()
    at("#textures button").last.click()
    expect(at("#summary")).to_contain_text("different place")
    expect(at("#results [data-value=plan] strong")).to_have_text("No refill")
    expect(at("#match")).to_contain_text("site 6")
    at("#results [data-value=rewired]").click()
    expect(at("#policy")).to_have_value("rewired")
    page.reload(wait_until="networkidle")
    expect(at("#textures button").last).to_have_attribute("aria-pressed", "true")
    expect(at("#policy")).to_have_value("rewired")
    at("#world").fill("256")
    at("#world").press("Enter")
    at("#next").click()
    expect(at("#world")).to_have_value("1")
    at("#prev").click()
    expect(at("#world")).to_have_value("256")
    at("#body").select_option("network")
    at("#policy").select_option("random")
    expect(at("#scores .bar")).to_have_count(3)
    at("#explore").press("Home")
    expect(at("#clock")).to_have_text("Explore 1 of 192")
    expect(at("#coverage")).to_have_text("1 of 32 records used")
    at("#explore").press("ArrowRight")
    page.wait_for_function("location.search.includes('move=-190')")
    page.reload(wait_until="networkidle")
    expect(at("#clock")).to_have_text("Explore 2 of 192")
    at("#explore").press("End")
    expect(at("#clock")).to_have_text("Move 1 of 6")
    at("#reset").click()
    at("#body").select_option("volume")
    at("#world").fill("29")
    at("#world").press("Enter")
    at("#textures button").last.click()
    expect(at("#scores .bar")).to_have_count(6)
    expect(at("#direction")).to_contain_text("Site 3 to site 9")
    # The one-step movement wraps across the edge of a slice.
    expect(at("#worldMap line")).to_have_count(2)
    for width in [1280, 1024, 930, 768, 660, 540, 390, 320]:
        page.set_viewport_size({"width": width, "height": 900})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
        assert page.evaluate("""Array.from(document.querySelectorAll(".group button"))
            .every(b=> b.scrollWidth<=b.clientWidth+1 && b.getBoundingClientRect().right<=b.parentElement.getBoundingClientRect().right+1)"""), (
            width
        )
        if width == 390:
            page.screenshot(path=out / "volume.png", full_page=True)
    at("#reset").click()
    expect(at("#world")).to_have_value("9")
    expect(at("#need button").first).to_have_attribute("aria-pressed", "true")
    expect(at("#notice")).to_be_hidden()
    assert not errors, errors
    print(
        "Verified all bodies, both needs, wrapped movement, restored exploration and controls from 320 to 1340 px"
    )
    browser.close()
