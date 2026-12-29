"""Check the guided return, paired replay, control paths and mobile layout."""

import argparse
import shutil
from urllib.parse import parse_qs, urljoin, urlparse

from playwright.sync_api import expect, sync_playwright


def check(page, base, *, series=False):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.emulate_media(reduced_motion="reduce")
    page.add_init_script("""Object.defineProperty(navigator, "clipboard", {
       value:{writeText:async s=>{window.copied=s}},configurable:true})""")
    url = urljoin(base, "again.html")
    page.goto(url, wait_until="networkidle")
    page.set_default_timeout(5000)

    def el(s):
        return page.locator("#" + s)

    def seek(key, n):
        el(key).evaluate("(e,x)=>{e.value=x;e.dispatchEvent(new Event('input'))}", n)

    def alive():
        assert not errors, errors
        assert page.evaluate("! /undefined|NaN|Infinity/.test(document.body.innerText)")
        assert page.evaluate("!document.querySelector('[style*=NaN]')")

    def visit(index):
        el("history button").nth(index - 1).click()
        expect(el("title")).to_have_text(f"Trip {index} of 12")

    alive()
    expect(el("time")).to_have_value("57")
    expect(el("go")).to_have_text("Swap the logs")
    expect(el("history .ate")).to_have_count(4)
    expect(el("pairedTrip")).to_have_text("Trip 6")
    expect(el("real b")).to_have_text("Ate on step 103")
    expect(el("opposite b")).to_have_text("No meal in 120 steps")
    for t, end, h in [
        (5, 120, "Dinner missed"),
        (6, 103, "A change of route"),
        (6, 120, "Fooled by one signal"),
        (7, 103, "Back to the berry"),
    ]:
        el("go").click()
        expect(el("title")).to_have_text(f"Trip {t} of 12")
        expect(el("time")).to_have_value(str(end))
        expect(el("headline")).to_have_text(h)
    el("go").click()
    expect(el("custom")).to_have_js_property("open", True)
    el("real button").click()
    expect(el("time")).to_have_value("103")
    expect(el("message")).to_have_value("real")
    el("opposite button").click()
    expect(el("time")).to_have_value("120")
    expect(el("message")).to_have_value("meal")
    el("brain summary").click()
    expect(el("effect")).to_contain_text("5.6° left")
    expect(el("effect")).to_contain_text("26.7° left")
    el("earlier").click()
    expect(el("pairedTrip")).to_have_text("Trip 5")
    el("later").click()
    seek("both", 10)
    el("pairPlay").click()
    expect(el("pairPlay")).to_have_text("Pause")
    el("pairPlay").click()
    expect(el("pairPlay")).to_have_text("Continue")
    el("message").select_option("real")
    el("twin").click()
    expect(el("name")).to_have_text("Cedar")
    expect(el("trail")).to_have_text("Blue")
    expect(el("time")).to_have_value("120")
    el("twin").click()
    el("swap").click()
    expect(el("path")).to_have_value("lower")
    expect(el("schedule")).to_have_value("custom")
    el("forget").click()
    expect(el("message")).to_have_value("erase")
    seek("time", 11)
    el("clearing").press("ArrowLeft")
    expect(el("time")).to_have_value("10")
    el("earlier").click()
    el("scenario").select_option("same")
    el("share").click()
    link = page.evaluate("window.copied")
    q = parse_qs(urlparse(link).query)
    assert {"short", "signals", "step", "compare", "test"} <= q.keys(), link
    page.goto(link, wait_until="networkidle")
    expect(el("title")).to_have_text("Trip 6 of 12")
    expect(el("time")).to_have_value("10")
    expect(el("message")).to_have_value("erase")
    expect(el("scenario")).to_have_value("same")
    expect(el("pairedTrip")).to_have_text("Trip 5")
    expect(el("path")).to_have_value("lower")
    el("custom summary").click()
    el("brain summary").click()
    el("exceptions summary").click()
    expect(el("roster button")).to_have_count(24)
    expect(el("roster .fixed")).to_have_count(5)
    for width in (1440, 1100, 899, 826, 770, 702, 621, 512, 390, 375, 320):
        page.set_viewport_size({"width": width, "height": 830})
        page.evaluate(
            "() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
        )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
        for selector in (
            "#walk",
            "#history",
            ".editor",
            ".twins",
            "#brain",
            "#study",
            "#plot",
            "#stepControls",
            "#individuals",
        ):
            node = page.locator(selector)
            assert node.evaluate("s => s.scrollWidth <= s.clientWidth + 1"), (
                width,
                selector,
            )
        bounds = el("go").bounding_box()
        trips = el("trips").bounding_box()
        assert (
            trips["x"] >= bounds["x"] + bounds["width"]
            or trips["y"] >= bounds["y"] + bounds["height"]
        ), width
        alive()
    page.set_viewport_size({"width": 1280, "height": 900})
    el("roster .fixed").first.click()
    expect(el("name")).to_have_text("Beetle 2")
    expect(el("title")).to_have_text("Trip 6 of 12")
    expect(el("pair")).to_have_value("361002")
    visit(1)
    expect(el("message")).to_be_disabled()
    expect(el("forget")).to_be_disabled()
    visit(12)
    el("field").select_option("24")
    el("path").select_option("lower")
    for i in range(27):
        el("pair").select_option(index=i)
        alive()
    el("method").select_option("steady")
    for option in ("once", "false_meal", "three", "erase", "same"):
        el("schedule").select_option(option)
        expect(el("schedule")).to_have_value(option)
        el("scenario").select_option(option)
        expect(el("plot button")).to_have_count(12)
        el("plot button").last.click()
        expect(el("signalTitle")).to_contain_text("Trip 12")
        el("walkTest").click()
        expect(el("name")).to_have_text("Hazel")
        expect(el("schedule")).to_have_value(option)
        alive()
    el("reset").click()
    expect(el("scenario")).to_have_value("once")
    expect(el("evidence")).to_contain_text("61.6%")
    expect(el("evidence")).to_contain_text("21 of 24")
    page.emulate_media(reduced_motion="no-preference")
    page.goto(url, wait_until="networkidle")
    expect(el("play")).to_have_text("Pause")
    expect(el("time")).to_have_value("57", timeout=12500)
    expect(el("play")).to_have_text("Replay")
    el("go").click()
    expect(el("play")).to_have_text("Pause")
    el("play").click()
    expect(el("play")).to_have_text("Play")
    if series:
        el("custom summary").click()
        el("watch").click()
        expect(el("watch")).to_have_text("Pause series")
        expect(el("title")).to_have_text("Trip 12 of 12", timeout=105000)
        expect(el("play")).to_have_text("Replay", timeout=14000)
        expect(el("history .ate, #history .miss")).to_have_count(12)
    alive()
    print(
        "Guided 4–7, changing the past, twin brains, 27 pairs, five tests, custom links, 11 widths, playback passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8877/")
    parser.add_argument("--series", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(), args.base, series=args.series)
        browser.close()
