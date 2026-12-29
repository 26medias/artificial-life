"""Check observer decisions, optical edits, navigation and small screens."""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8703/witness.html"
out = Path("runs/witness-browser")
out.mkdir(exist_ok=True, parents=True)

with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = browser.new_page(viewport={"width": 1320, "height": 1024})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(20000)
    expect.set_options(timeout=20000)
    at = page.locator
    page.goto(url, wait_until="networkidle")
    expect(at("#notice")).to_be_hidden()
    expect(at("#count")).to_have_text("Frame 3 / 8")
    expect(at("#match")).to_contain_text("archived")
    expect(at("#choices strong")).to_have_text(["A · Opened (+1)", "B · Closed (0)"])
    expect(at("#choices b")).to_have_text([">99.9% open", "<0.1% open"])
    expect(at("#direction")).to_contain_text("Ray 13")
    assert at(".matrix span").count() == 96
    page.screenshot(path=out / "observer.png", full_page=True)
    at("#frame").press("End")
    expect(at("#phase")).to_have_text("First offer.")
    assert page.evaluate("""document.getElementById('scene0').toDataURL() ===
        document.getElementById('scene1').toDataURL()""")
    expect(at("#values0")).to_contain_text("Offer")
    at("#play").click()
    expect(at("#count")).to_have_text("Frame 1 / 8")
    at("#play").click()
    at("#frame").press("ArrowRight")
    at("#frame").press("ArrowRight")
    original = at("#memory0 span").evaluate_all("(nodes)=>nodes.map(x=>x.title)")
    for arm in ("exchange", "reverse"):
        at("#arm").select_option(arm)
        expect(at("#choices strong")).to_have_text(
            ["A · Closed (0)", "B · Opened (−1)"]
        )
        assert original == at("#memory1 span").evaluate_all(
            "(nodes)=>nodes.map(x=>x.title)"
        )
    for arm in ("erase", "constant"):
        at("#arm").select_option(arm)
        a, b = at("#choices b").all_text_contents()
        assert a == b
    expect(at("#dim")).to_be_disabled()
    for arm in ("offset", "rotated", "unrelated", "visible"):
        at("#arm").select_option(arm)
        expect(at("#match")).to_contain_text("archived")
    at("#dim").press("Home")
    expect(at("#match")).to_contain_text("archived")
    at("#dim").press("ArrowRight")
    expect(at("#amount")).to_have_text("1%")
    expect(at("#match")).to_contain_text("New prediction")
    at("#eye1").click(position={"x": 1, "y": 3})
    expect(at("#ray")).to_have_value("1")
    at("#ray").press("End")
    expect(at("#direction")).to_contain_text("Ray 64")
    at("#world").select_option("16")
    at("#seed").select_option("237112")
    at("#training").select_option("independent")
    expect(at("#notice")).to_be_hidden()
    page.reload(wait_until="networkidle")
    for key, value in (
        ("dim", "1"),
        ("seed", "237112"),
        ("world", "16"),
        ("training", "independent"),
        ("ray", "64"),
    ):
        expect(at("#" + key)).to_have_value(value)
    at("#follow").click()
    expect(at("#follow")).to_have_attribute("aria-pressed", "true")
    at("#scene0").click(position={"x": 1, "y": 2})
    expect(at("#follow")).to_have_attribute("aria-pressed", "false")
    at("#arm").select_option("reverse")
    for width in [1280, 1024, 910, 876, 875, 760, 621, 620, 482, 390, 366, 360, 320]:
        page.set_viewport_size({"width": width, "height": 920})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
        assert page.evaluate("""Array.from(document.querySelectorAll('canvas')).every(
            c=>c.clientWidth>120 && c.clientHeight<=c.clientWidth &&
            (!c.classList.contains('heat') || c.clientHeight<c.clientWidth/3)
        )"""), width
        if width == 390:
            page.screenshot(path=out / "narrow.png", full_page=True)
    at("#reset").click()
    expect(at("#count")).to_have_text("Frame 3 / 8")
    expect(at("#dim")).to_have_value("80")
    expect(at("#seed")).to_have_value("237102")
    page.goto(url + "?seed=1&training=wrong&arm=bogus&dim=801&frame=0&ray=-2")
    expect(at("#notice")).to_be_hidden()
    expect(at("#training")).to_have_value("paired")
    expect(at("#choices strong")).to_have_text(["A · Opened (+1)", "B · Closed (0)"])
    assert not errors, errors
    print(
        "Verified eight treatments, live predictions, replay links and layouts from 320 to 1320 px"
    )
    browser.close()
