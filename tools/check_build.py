"""Build a working creature, move one decision and replay an exported body."""

import argparse
import json
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.emulate_media(reduced_motion="reduce")
    page.add_init_script("""Object.defineProperty(navigator, "clipboard", {
       value:{writeText:async s=>{window.copied=s}},configurable:true})""")
    page.goto(urljoin(base, "build.html"), wait_until="networkidle")

    def el(s):
        return page.locator("#" + s)

    def draw(v):
        el("draw").evaluate(
            "(e,x)=>{e.value=x;e.dispatchEvent(new Event('input'))}", str(v)
        )

    expect(el("app")).to_be_visible()
    expect(el("parent .receipt")).to_contain_text("Arm G")
    expect(el("child .receipt")).to_contain_text("Arm E")
    expect(el("parent .result")).to_contain_text("14")
    expect(el("child .result")).to_contain_text("48")
    expect(el("odds")).to_contain_text("65.1%")
    expect(el("odds")).to_contain_text("70.7%")
    expect(el("trials button")).to_have_count(16)
    expect(el("score")).to_contain_text("8 of 16")
    draw(5800)
    expect(el("after")).to_contain_text("Both live")
    draw(9500)
    expect(el("after")).to_contain_text("Neither survives")
    el("restore").click()
    expect(el("chosen")).to_have_text("Open E")
    el("other").click()
    expect(el("child .result")).to_contain_text("Too injured at step 4")
    expect(el("story")).to_contain_text("C instead")
    draw(8400)
    expect(el("after")).to_contain_text("Only your design survives")
    el("copy").click()
    url = page.evaluate("window.copied")
    page.goto(url, wait_until="networkidle")
    expect(el("chance")).to_be_in_viewport()
    expect(el("after")).to_contain_text("Only your design survives")
    expect(el("child .result")).to_contain_text("Too injured at step 4")
    el("reset").click()
    page.locator('[data-slot="B"]').click()
    expect(el("story")).to_contain_text("identical creatures")
    el("walk").check()
    el("recall").uncheck()
    page.locator('[data-reach="1.8"]').click()
    page.locator('[data-slot="F"]').click()
    with page.expect_download() as info:
        el("save").click()
    file = info.value.path()
    spec = {
        "arms": "10101110",
        "walk": True,
        "recall": False,
        "version": 1,
        "reach": 1.8,
    }
    assert json.loads(file.read_text()) == spec
    before = el("trials").inner_text()
    el("reset").click()
    el("file").set_input_files(str(file))
    expect(el("walk")).to_be_checked()
    expect(el("recall")).not_to_be_checked()
    assert json.loads(el("plan").inner_text()) == spec
    assert el("trials").inner_text() == before
    el("file").set_input_files(
        {"name": "empty.json", "mimeType": "application/json", "buffer": b"{}"}
    )
    expect(el("notice")).to_contain_text("couldn")
    assert json.loads(el("plan").inner_text()) == spec
    el("trials button").nth(7).click()
    expect(el("shore")).to_have_value("7")
    el("decision").select_option("0")
    expect(el("step")).to_have_value("1")
    el("play").click()
    expect(el("now")).to_contain_text("2", timeout=5000)
    el("play").click()
    el("reset").click()
    for w in (1440, 1050, 899, 770, 702, 621, 512, 390, 375, 320):
        page.set_viewport_size({"width": w, "height": 840})
        page.wait_for_timeout(75)
        assert page.evaluate("""document.documentElement.scrollWidth<=innerWidth&&
         [...document.querySelectorAll('canvas')].every(c=>c.width>10&&
         c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(n=>n))"""), w
    page.locator('[data-arms="10001000"]').click()
    page.locator('[data-slot="E"]').click()
    page.locator('[data-slot="A"]').click()
    expect(el("count")).to_have_text("1 arm")
    expect(el("instructions")).to_contain_text("Keep one arm")
    for shape, reach in (("10000000", "0.8"), ("11111111", "1.8")):
        page.goto(
            urljoin(base, f"build.html?arms={shape}&reach={reach}&walk=1"),
            wait_until="networkidle",
        )
        page.evaluate("""() => {
         const s=document.getElementById("shore");
         for (let i=0;i<16;i++){
             s.value=i;
             s.dispatchEvent(new Event("change"));
             const step=document.getElementById("step");
             step.value=step.max;step.dispatchEvent(new Event("input"));
             if (document.documentElement.scrollWidth>innerWidth)throw Error("overflow "+i);
             if (/undefined|NaN|Infinity/.test(document.querySelector("main").innerText))throw Error("text "+i);
         }
        }""")
    assert not errors, errors
    print(
        "Body assembly, step alternatives, sharing, downloads, replay and 10 widths passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8802/")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(), parser.parse_args().base)
        browser.close()
