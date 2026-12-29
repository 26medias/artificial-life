"""Inspect the return figure, movement controls and shared view in a browser."""

import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8713/returns.html"
OUT = Path("runs/returns-check")
OUT.mkdir(parents=True, exist_ok=True)


def check(page):
    failures = []
    page.on("pageerror", lambda e: failures.append(str(e)))
    page.set_default_timeout(12000)
    at = page.locator
    page.goto(URL, wait_until="networkidle")
    expect(at("#error")).to_be_hidden()
    expect(at("#answer")).to_contain_text("Both went left")
    expect(at("#table button")).to_have_count(33)
    expect(at("#brain")).to_have_value("227104")
    at("[data-route=reverse]").click()
    expect(at("#answer")).to_contain_text("Both went right")
    at("#try").click()
    expect(at("#answer")).to_contain_text("Each copy")
    expect(at("#fitLabel")).to_contain_text("+81.3")
    at("#move").press("Home")
    expect(at("#out0")).to_have_text("Guided path")
    for _ in range(4):
        at("#move").press("ArrowRight")
    expect(at("#phase")).to_have_text("Release")
    at("#move").press("End")
    at("#play").click()
    expect(at("#play")).to_contain_text("Pause")
    expect(at("#out0")).to_have_text("Guided path")
    at("#play").click()
    at("#move").press("End")
    at("#policy").select_option("repeat")
    expect(at("#change")).to_be_disabled()
    expect(at("#answer")).to_contain_text("Both missed")
    at("#policy").select_option("scarce")
    expect(at("#answer")).to_contain_text("Each copy")
    at("#policy").select_option("fixed")
    at("#first").select_option("1")
    at("#change").select_option("hide")
    expect(at("#fitLabel")).to_contain_text("0.0")
    at("#previous").click()
    expect(at("#case")).to_have_value("512")
    at("#next").click()
    expect(at("#case")).to_have_value("1")
    at("#case").fill("137")
    at("#case").press("Enter")
    at("#change").select_option("exchange")
    at("#table tr").first.locator("button").last.click()
    expect(at("#fitLabel")).to_contain_text("227102")
    before = at("#answer").inner_text()
    page.reload(wait_until="networkidle")
    expect(at("#answer")).to_have_text(before)
    for name, value in (
        ("brain", "227102"),
        ("change", "exchange"),
        ("first", "1"),
        ("case", "137"),
    ):
        expect(at("#" + name)).to_have_value(value)
    for n in range(227103, 227113):
        at("#brain").select_option(str(n))
        expect(at("#fitLabel")).to_contain_text(str(n))
    at("#reset").click()
    expect(at("#answer")).to_contain_text("Both went left")
    at("#try").click()
    page.evaluate("window.scrollTo(0,0)")
    for w, h in (
        (1440, 940),
        (1080, 740),
        (801, 796),
        (691, 834),
        (660, 800),
        (390, 844),
        (320, 675),
    ):
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(100)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        assert page.evaluate(
            "Array.from(document.querySelectorAll('canvas')).every(c=>c.width>245&&c.height>130)"
        ), w
        if w in (1440, 390, 320):
            page.screenshot(path=OUT / f"view-{w}.png", full_page=True)
    expect(at("#error")).to_be_hidden()
    assert not failures, failures
    print(
        "All eleven recordings, paired choices, reference policies, address and layout checked",
        URL,
    )


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        expect.set_options(timeout=15000)
        check(browser.new_page(reduced_motion="reduce"))
        browser.close()
