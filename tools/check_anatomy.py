"""Check illustrations, lesson controls, input records and adaptive layouts."""

import argparse
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.emulate_media(reduced_motion="reduce")
    page.add_init_script("""Object.defineProperty(navigator,"clipboard",{configurable:true,value:{
        writeText:async s=>window.saved=s
    }})""")
    page.goto(urljoin(base, "anatomy.html"), wait_until="networkidle")
    page.set_default_timeout(6000)

    def el(key):
        return page.locator("#" + key)

    def species(k):
        return page.locator(f'[data-animal="{k}"]')

    def change():
        el("change").click()

    def advance():
        el("next").click()

    def stable():
        assert not errors, errors
        assert page.evaluate("!/undefined|NaN|Infinity/.test(document.body.innerText)")
        assert el("scene").evaluate(
            """el=>el.width>100&&el.getContext("2d").getImageData(0,0,el.width,el.height).data.some(x=>x>0)"""
        )
        expect(el("chain [aria-pressed=true]")).to_have_count(1)

    stable()
    expect(el("label")).to_have_text("A log in the way")
    expect(el("values strong")).to_have_text(["0.15", "Yes", "Yes"])
    change()
    expect(el("values strong")).to_have_text(["0.15", "No", "No"])
    advance()
    expect(el("values strong").last).to_have_text("0.089")
    change()
    expect(el("values strong").last).to_have_text("−0.999")
    advance()
    expect(el("label")).to_contain_text("27.5° left")
    change()
    expect(el("label")).to_contain_text("2.4° right")
    advance()
    expect(el("values strong")).to_have_text(["111", "Yes", "Yes"])
    el("inside summary").click()
    expect(el("className")).to_have_text("Clearing")
    el("fields button").nth(5).click()
    expect(el("className")).to_contain_text("Turning")
    assert el("first").inner_text() != el("second").inner_text()
    species("feeder").click()
    advance()
    expect(el("values strong")).to_have_text(["25.9%", "25.6%", "0.2%"])
    change()
    expect(el("className")).to_have_text("Reach")
    expect(el("values strong")).to_have_text(["4", "5", "1.2"])
    el("copy").click()
    url = page.evaluate("window.saved")
    page.goto(url, wait_until="networkidle")
    expect(el("change")).to_have_attribute("aria-pressed", "true")
    expect(el("label")).to_have_text("A bite pulls Nori forward")
    el("inside summary").click()
    el("fields button").first.click()
    assert el("first").inner_text() == el("second").inner_text()
    el("fields button").last.click()
    assert el("first").inner_text() != el("second").inner_text()
    species("hopper").click()
    expect(el("values strong").first).to_have_text("0.1856")
    change()
    expect(el("values strong").first).to_have_text("0.0000")
    advance()
    advance()
    advance()
    expect(el("values strong")).to_have_text(["11", "0.0161", "0.5111"])
    change()
    expect(el("values strong")).to_have_text(["10", "0.0161", "0.5111"])
    el("restore").click()
    for i in range(12):
        el("parts .component").nth(i).click()
        expect(el("chain button").nth(i // 3)).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".animals button").nth(i % 3)).to_have_attribute(
            "aria-pressed", "true"
        )
        stable()
    for width in (1440, 1100, 900, 826, 770, 685, 621, 512, 390, 375, 320):
        page.set_viewport_size({"width": width, "height": 830})
        for kind in ("hopper", "feeder", "beetle"):
            species(kind).click()
            page.evaluate(
                "() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            ), (width, kind)
            for sel in (
                ".animals",
                "#chain",
                "#focus",
                "#parts",
                "#inside",
                "#numbers",
            ):
                assert page.locator(sel).evaluate(
                    "e=>e.scrollWidth<=e.clientWidth+1"
                ), (sel, width, kind)
            if width <= 510:
                assert el("next").bounding_box()["y"] + page.evaluate("scrollY") < 700
            stable()
    page.emulate_media(reduced_motion="no-preference")
    page.set_viewport_size({"width": 1200, "height": 900})
    species("hopper").click()
    advance()
    advance()
    page.wait_for_timeout(535)
    image = el("scene").evaluate("el=>el.toDataURL()")
    page.wait_for_timeout(1010)
    assert image != el("scene").evaluate("el=>el.toDataURL()")
    stable()
    print(
        "All 12 parts, 3 interventions, paired records, share links, movement and 11 widths passed",
        base,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", nargs="?", default="http://127.0.0.1:8877/")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(), p.parse_args().base)
        browser.close()
