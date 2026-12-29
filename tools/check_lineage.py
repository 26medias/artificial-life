"""Exercise the live two-tip experiment, family browser and shared links."""

import argparse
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
    url = urljoin(base, "lineage.html")
    page.goto(url, wait_until="networkidle")

    def el(s):
        return page.locator("#" + s)

    def change(key, n):
        el(key).evaluate("(e,x)=>{e.value=x;e.dispatchEvent(new Event('input'))}", n)

    def alive():
        assert not errors, errors
        assert page.evaluate(
            """! /undefined|NaN|Infinity/.test(document.body.innerText)"""
        )

    expect(el("meal")).to_have_value("3")
    expect(el("twins .receipt").first).to_contain_text("2.19 food")
    expect(el("twins .receipt").last).to_contain_text("1.17 food")
    el("turn").click()
    expect(el("meal")).to_have_value("13")
    expect(el("twins .result").last).to_contain_text("Starves at step 13")
    expect(el("twins .meters").last.locator("b").last).to_have_text("12")
    el("turn").click()
    expect(el("contrast")).to_have_value("drift")
    change("meal", 48)
    expect(el("twins .result").last).to_contain_text("Survives")
    el("shore").select_option("7")
    for setting in ("rooted", "hidden", "eighth"):
        el("contrast").select_option(setting)
        for j in range(4):
            el("forms button").nth(j).click()
            expect(el("forms button").nth(j)).to_have_attribute("aria-pressed", "true")
            change("meal", 48)
            alive()
    el("start").click()
    el("tour button").first.click()
    expect(el("meal")).to_have_value("4")
    el("tour button").first.click()
    el("start").click()
    expect(el("census")).to_be_visible()
    expect(el("groups .school button")).to_have_count(128)
    expect(el("groups .school").first.locator("button.straight")).to_have_count(54)
    expect(el("groups .school").last.locator("button.straight")).to_have_count(0)
    el("current").click()
    expect(el("groups .school").last.locator("button.straight")).to_have_count(51)
    el("evolve").click()
    expect(el("generation")).to_have_value("1")
    el("evolve").click()
    change("generation", 0)
    expect(el("groups .school button.straight")).to_have_count(32)
    change("generation", 24)
    el("groups .school button").nth(1).click()
    expect(el("history")).to_be_visible()
    expect(el("who")).to_contain_text("Parent #")
    expect(el("trail button")).to_have_count(25)
    el("trail button").nth(1).click()
    expect(el("relative")).to_contain_text("#55")
    expect(el("record")).to_contain_text("4 children")
    expect(el("familyTrace")).to_contain_text("51 of 64")
    el("parentLink").click()
    expect(el("relative")).to_contain_text("#57")
    el("children").select_option("54")
    change("past", 34)
    el("share").click()
    original = page.evaluate("window.copied")
    assert "born=1&member=55&step=34" in original
    page.goto(original, wait_until="networkidle")
    expect(el("past")).to_have_value("34")
    expect(el("relation")).to_contain_text("90°")
    expect(el("relation")).to_contain_text("180°")
    el("follow").click()
    expect(el("history")).not_to_be_visible()
    expect(el("groups .member")).to_have_count(51)
    el("remove").click()
    el("traceBoth").click()
    expect(el("groups .member")).to_have_count(54)
    expect(el("highlight")).to_contain_text("51 vs 3")
    el("permalink").click()
    link = page.evaluate("window.copied")
    assert "follow=both" in link
    page.goto(link, wait_until="networkidle")
    expect(el("groups .member")).to_have_count(54)
    change("generation", 1)
    expect(el("groups .member")).to_have_count(2)
    el("treatment").select_option("neutral")
    el("groups .school").last.locator("button").nth(1).click()
    expect(el("record")).to_contain_text("No lives")
    expect(el("ancestor")).not_to_be_visible()
    page.keyboard.press("Escape")
    el("treatment").select_option("hidden")
    for group in [14, 16, 2, 1]:
        el("group").select_option(str(group))
        expect(el("census")).to_be_visible()
        el("mutation").click()
        expect(el("relation")).to_contain_text(f"group {group}.")
        expect(el("relation")).to_contain_text("mutation")
        el("close").click()
    el("treatment").select_option("eighth")
    change("generation", 24)
    for w in (1440, 1050, 899, 770, 702, 621, 512, 390, 375, 320):
        page.set_viewport_size({"width": w, "height": 840})
        page.wait_for_timeout(75)
        assert page.evaluate("""document.documentElement.scrollWidth<=innerWidth&&
         [...document.querySelectorAll('#twins canvas')].every(c=>c.width>10&&
         c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(n=>n)) &&
         [...document.querySelectorAll('#meals .panel,#fate,.transport:not(dialog *),#chart')].every(e=>e.scrollWidth<=e.clientWidth+1)"""), (
            w
        )
        el("groups .school button").first.click()
        assert page.evaluate(
            """document.querySelector('dialog').scrollWidth<=document.querySelector('dialog').clientWidth+1"""
        ), w
        el("close").click()
    alive()
    page.set_viewport_size({"width": 1280, "height": 930})
    page.emulate_media(reduced_motion="no-preference")
    page.goto(url, wait_until="networkidle")
    expect(el("tour button").first).to_have_text("Pause")
    expect(el("meal")).to_have_value("13", timeout=22000)
    expect(el("tour button").first).to_have_text("Play")
    el("traceBoth").click()
    expect(el("evolve")).to_have_text("Pause")
    expect(el("generation")).to_have_value("24", timeout=20000)
    expect(el("highlight")).to_contain_text("51 vs 3")
    alive()
    print(
        "Live feeding, 10 widths, neutral and selected ancestry, replay, family links and automatic playback passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8877/")
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(), parser.parse_args().base)
        browser.close()
