"""Check that the signal intervention, playback and numerical readouts agree."""

import argparse
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    page.emulate_media(reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda x: errors.append(str(x)))
    page.on("console", lambda x: errors.append(x.text) if x.type == "error" else None)
    page.set_default_timeout(14000)
    url = urljoin(base, "brain.html")
    page.goto(url + "#signals", wait_until="networkidle")

    def e(name):
        return page.locator("#" + name)

    def result(keep, new):
        expect(e("sw-out0")).to_have_text(keep)
        expect(e("sw-out1")).to_have_text(new)
        assert not errors, errors
        assert not page.evaluate(
            "/undefined|NaN|Infinity/.test(document.querySelector('#training').innerText)"
        )

    result("Escaped", "Bitten")
    expect(e("sw-policy")).to_have_value("197017")
    expect(e("sc-long")).to_have_text("35 / 256")
    expect(e("sc-fixed")).to_have_text("256 / 256")
    expect(e("sw-motion1")).to_have_text("0.834")
    e("sc-after").click()
    result("Escaped", "Bitten")
    expect(e("sc-long-name")).to_have_text("Wait after the bite")
    e("sc-before").click()
    e("sw-next").click()
    result("Bitten", "Escaped")
    expect(e("sw-motion0")).to_have_text("0.834")
    expect(e("sw-motion1")).to_have_text("0.114")
    e("sw-time").press("Home")
    e("sw-time").press("ArrowRight")
    expect(e("sc-read0").locator("li b")).to_have_text(
        ["0.697", "0.627", "0.741", "0.834"]
    )
    expect(e("sc-read1").locator("li b")).to_have_text(
        ["0.697", "0.627", "0.741", "0.114"]
    )
    expect(e("sc-read1").locator("dd").nth(2)).to_have_text("0.130")
    e("sc-charge").click()
    expect(e("sc-speed")).to_have_text("Move 13 · 0.27 vs 1.02 units/s")
    expect(e("sw-time")).to_have_value("13")
    expect(e("sc-pace0").locator("b")).to_have_text("0.27 units/s")
    expect(e("sc-pace1").locator("b")).to_have_text("1.02 units/s")
    expect(e("sw-result")).to_have_text("The charge begins.")
    url2 = e("sw-share").get_attribute("href")
    assert (
        "restore=4" in url2
        and "network=197017" in url2
        and "move=13" in url2
        and url2.endswith("#signals")
    )
    expect(e("sw-share")).to_have_text("Link to this move")
    page.goto(url2, wait_until="networkidle")
    expect(e("sc-speed")).to_have_text("Move 13 · 0.27 vs 1.02 units/s")
    result("Charging", "Charging")
    e("sw-time").press("End")
    expect(e("sw-share")).to_have_text("Link to this test")
    assert "move=" not in e("sw-share").get_attribute("href")
    result("Bitten", "Escaped")
    e("sc-counter").click()
    result("Escaped", "Escaped")
    expect(e("sc-long")).to_have_text("256 / 256")
    e("sw-rewind").click()
    result("Bitten", "Bitten")
    expect(e("sw-count")).to_have_text("0 of 1,200")
    e("sw-wait").click()
    result("Escaped", "Escaped")
    e("sc-counter").click()
    result("Bitten", "Escaped")
    for w in (1440, 1150, 1041, 1040, 832, 761, 741, 694, 600, 520, 420, 390, 360, 320):
        page.set_viewport_size({"width": w, "height": 920})
        page.wait_for_timeout(60)
        assert page.evaluate("""()=>{
         const title=document.querySelector('#sc-title')
         const boxes=document.querySelectorAll('.sc-cards li,.sc-cards section,#training button,.sc-controls,.sw-tabs,.sc-details,.sw-head')
         return title.clientHeight>0 && document.documentElement.scrollWidth<=innerWidth &&
           [...boxes].every(e=>e.scrollWidth<=e.clientWidth+1)
        }"""), w
    page.emulate_media(reduced_motion="no-preference")
    e("sc-reset").click()
    e("sw-play").scroll_into_view_if_needed()
    expect(e("sw-play")).to_have_text("Replay", timeout=12500)
    result("Escaped", "Bitten")
    print(
        "Wait order, restored levels, charge, second network, training, share, playback, 14 widths passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8765/")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(viewport={"width": 1376, "height": 945}), args.base)
        browser.close()
