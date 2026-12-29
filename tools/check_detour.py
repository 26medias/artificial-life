"""Exercise a real neural walker, the editable field, signal interventions and training."""

import argparse
import shutil
from urllib.parse import parse_qs, urljoin, urlparse

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.emulate_media(reduced_motion="reduce")
    page.add_init_script("""Object.defineProperty(navigator, "clipboard", {
       value:{writeText:async s=>{window.copied=s}},configurable:true})""")
    url = urljoin(base, "detour.html")
    page.goto(url, wait_until="networkidle")
    page.set_default_timeout(5000)

    def el(s):
        return page.locator("#" + s)

    def change(key, n):
        el(key).evaluate("(e,x)=>{e.value=x;e.dispatchEvent(new Event('input'))}", n)

    def alive():
        assert not errors, errors
        assert page.evaluate(
            """! /undefined|NaN|Infinity/.test(document.body.innerText)"""
        )
        assert page.evaluate("!document.querySelector('[style*=NaN]')")

    alive()
    expect(el("time")).to_have_value("79")
    expect(el("event")).to_have_text("Bean found it.")
    expect(el("stepLabel")).to_have_text("Step 9")
    expect(el("actual")).to_have_text("27° left")
    expect(el("branch")).to_have_text("2° right")
    expect(el("matrix button")).to_have_count(49)
    assert el("readings i").nth(3).bounding_box()["width"] > 40
    el("challenge").click()
    expect(el("world")).to_have_value("lower")
    expect(el("time")).to_have_value("120")
    expect(el("event")).to_contain_text("ran out")
    el("challenge").click()
    expect(el("brain")).to_have_value("350101")
    expect(el("time")).to_have_value("72")
    el("choose [data-layout=upper]").click()
    expect(el("time")).to_have_value("120")
    el("animals [data-brain='350102']").click()
    expect(el("time")).to_have_value("79")
    el("world").select_option("pocket")
    change("time", 9)
    el("prev").click()
    expect(el("time")).to_have_value("8")
    el("next").click()
    el("atTime").click()
    expect(el("stepLabel")).to_have_text("Step 9")
    change("choice", 17)
    el("atContact").click()
    expect(el("choice")).to_have_value("9")
    el("whole").click()
    expect(el("sense")).to_have_value("no_touch")
    expect(el("time")).to_have_value("120")
    el("challenge").click()
    expect(el("sense")).to_have_value("intact")
    el("math summary").click()
    el("matrix button").last.click()
    expect(el("equation")).to_contain_text("bias", ignore_case=True)
    for width in (1440, 1100, 899, 770, 702, 621, 512, 390, 375, 320):
        page.set_viewport_size({"width": width, "height": 830})
        page.evaluate(
            "() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
        )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
        for control in (
            "#controls",
            "#choose",
            "#animals",
            "#inside .test",
            "#training .playround",
            "#measures",
        ):
            node = page.locator(control)
            assert node.evaluate("s=>s.scrollWidth <= s.clientWidth+1"), (
                width,
                control,
            )
        alive()
    page.set_viewport_size({"width": 1280, "height": 920})
    el("math summary").click()
    el("scent").uncheck()
    el("adjust summary").click()
    el("place").select_option("11")
    el("ground").select_option("open")
    expect(el("event")).to_contain_text("ran out")
    el("ground").select_option("mixed")
    for i in range(26):
        el("brain").select_option(index=i)
        expect(el("event")).to_contain_text("found it")
        alive()
    for i in range(8):
        el("world").select_option(index=i)
        el("sense").select_option(index=i)
        alive()
    el("reset").click()
    expect(el("scent")).to_be_checked()
    stage = el("stage")
    stage.scroll_into_view_if_needed()
    s = stage.bounding_box()
    stage.click(position={"x": 0.11 * s["width"], "y": 0.53 * s["height"]})
    expect(el("topic")).to_have_text("Your clearing")
    el("draw").click()
    s = stage.bounding_box()
    page.mouse.move(s["x"] + s["width"] * 0.72, s["y"] + s["height"] * 0.24)
    page.mouse.down()
    page.mouse.move(s["x"] + s["width"] * 0.72, s["y"] + s["height"] * 0.64, steps=10)
    page.mouse.up()
    expect(el("draw")).to_have_attribute("aria-pressed", "false")
    change("time", 6)
    el("copy").click()
    link = page.evaluate("window.copied")
    q = parse_qs(urlparse(link).query)
    assert {"berry", "wood"} <= q.keys(), link
    page.goto(link, wait_until="networkidle")
    expect(el("time")).to_have_value("6")
    expect(el("topic")).to_have_text("Your clearing")
    el("adjust summary").click()
    el("undo").click()
    expect(el("event")).to_have_text("Bean found it.")
    stage.press("ArrowUp")
    stage.press("Enter")
    expect(el("topic")).to_have_text("Your clearing")
    change("round", 0)
    expect(el("epoch")).to_have_text("Round 0")
    el("trainee button").last.click()
    change("round", 100)
    expect(el("laterText")).to_contain_text("72 steps")
    el("learn").click()
    expect(el("learn")).to_have_text("Pause training")
    el("learn").click()
    expect(el("learn")).to_have_text("Watch training")
    alive()
    page.emulate_media(reduced_motion="no-preference")
    page.goto(url, wait_until="networkidle")
    expect(el("play")).to_have_text("Pause")
    expect(el("time")).to_have_value("79", timeout=18000)
    expect(el("play")).to_have_text("Replay")
    el("challenge").click()
    expect(el("play")).to_have_text("Pause")
    el("play").click()
    expect(el("play")).to_have_text("Play")
    alive()
    print(
        "Two detours, eight interventions, 26 circuits, edit and restore, steering, playback, training and ten widths passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8877/")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(), parser.parse_args().base)
        browser.close()
