"""Exercise the training stage switcher, prepared bite, playback and deep links."""

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    page.emulate_media(reduced_motion="reduce")
    page.set_default_timeout(15000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    url = urljoin(base, "brain.html")
    page.goto(url + "#training", wait_until="networkidle")
    counts = json.loads(Path("docs/swimming-results.json").read_text())

    def el(key):
        return page.locator("#sw-" + key)

    def show(ends, n):
        expect(el("count")).to_have_text(f"{n:,} of 1,200")
        for index, end in enumerate(ends):
            expect(el(f"out{index}")).to_have_text(end)
        assert not errors, errors

    show(["Bitten"] * 2, 0)
    expect(el("none")).to_have_text("256")
    el("next").click()
    show(["Escaped"] * 2, 600)
    expect(el("both")).to_have_text("256")
    el("next").click()
    show(["Escaped", "Bitten"], 1100)
    expect(el("only")).to_have_text("256")
    el("next").click()
    show(["Escaped", "Bitten"], 1200)
    expect(el("only")).to_have_text("129")
    expect(el("motion0")).to_have_text("0.86 away")
    el("next").click()
    show(["Bitten"] * 2, 0)
    for i in range(13):
        el("stage").evaluate(
            "(e,n)=>{e.value=n;e.dispatchEvent(new Event('input'))}", 100 * i
        )
        expect(el("count")).to_have_text(f"{i * 100:,} of 1,200")
        want = counts["197011"][str(i * 100)]
        for k, v in zip(["only", "erased", "both", "none"], want, strict=True):
            expect(el(k)).to_have_text(str(v))
    for seed in counts:
        el("policy").select_option(seed)
        page.wait_for_function(
            "k => document.querySelector('#sw-share').href.includes('network='+k)",
            arg=seed,
        )
        expect(el("only")).to_have_text(str(counts[seed]["1200"][0]))
    el("seed").fill("42080")
    el("seed").press("Enter")
    el("other").click()
    expect(el("seed")).to_have_value("42081")
    link = el("share").get_attribute("href")
    assert "test=42081" in link, link
    page.goto(link, wait_until="networkidle")
    expect(el("seed")).to_have_value("42081")
    expect(el("policy")).to_have_value("197079")
    expect(el("stage")).to_have_value("1200")
    for w in (1440, 1120, 940, 846, 792, 761, 706, 620, 600, 530, 416, 390, 360, 320):
        page.set_viewport_size({"width": w, "height": 920})
        page.wait_for_timeout(80)
        assert page.evaluate("""()=>{
         const a=document.querySelector("#sw-water0"),b=document.querySelector("#sw-water1");
         const header=document.querySelector("header .wrap");
         return document.documentElement.scrollWidth<=innerWidth
          &&a.width>120&&b.width>120
          &&header.scrollWidth<=header.clientWidth+1
          &&[...document.querySelectorAll('#training article,#training button,#training .sw-fields')].every(e=>e.scrollWidth<=e.clientWidth+1)
        }"""), w
    page.goto(
        url + "?network=-2&updates=499&test=nan#training", wait_until="networkidle"
    )
    show(["Bitten"] * 2, 0)
    page.emulate_media(reduced_motion="no-preference")
    el("play").scroll_into_view_if_needed()
    el("play").click()
    page.wait_for_function("document.querySelector('#sw-time').valueAsNumber>=2")
    el("play").click()
    expect(el("play")).to_have_text("Play")
    el("time").press("Home")
    expect(el("out0")).to_have_text("Ready")
    el("time").press("ArrowRight")
    at_one = el("share").get_attribute("href")
    assert "move=1" in at_one
    page.goto(at_one, wait_until="networkidle")
    expect(el("time")).to_have_value("1")
    expect(el("play")).to_have_text("Play")
    el("play").click()
    expect(el("play")).to_have_text("Replay", timeout=12000)
    show(["Bitten"] * 2, 0)
    assert not errors, errors
    print(
        "Thirteen stages, eight networks, counts, sharing, playback and 14 widths passed",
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
