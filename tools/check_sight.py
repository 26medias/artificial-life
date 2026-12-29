"""Live inspection, example optics, pointer and keyboard, on narrow and wide screens."""

import argparse
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base, *, homepage=True):
    page.emulate_media(reduced_motion="reduce")
    page.set_default_timeout(15000)
    errors = []
    page.on("pageerror", lambda x: errors.append(str(x)))
    page.on("console", lambda x: errors.append(x.text) if x.type == "error" else None)
    url = urljoin(base, "vivarium.html")
    page.goto(url + "?eye=0", wait_until="networkidle")

    def e(key):
        return page.locator("#eye-" + key)

    def p(key):
        return page.locator("#pd-" + key)

    def tape():
        p("settings").click()
        with page.expect_download() as download:
            p("save").click()
        tape = download.value.path().read_bytes()
        page.keyboard.press("Escape")
        return tape

    def preset(n):
        return page.locator(f'[data-eye="{n}"]')

    def status(lit, weight):
        expect(e("light")).to_have_text(f"{lit} of 64")
        expect(e("score")).to_have_text(str(weight) + "%")
        assert not page.evaluate(
            "/undefined|NaN|Infinity/.test(document.querySelector('#pd-eye').innerText)"
        )
        assert not errors, errors

    expect(p("eye")).to_be_visible()
    status(0, 0)
    e("take").click()
    expect(e("event")).to_have_text("Same picture. Same push.")
    e("next").click()
    status(3, 4)
    expect(e("effect")).to_contain_text("12°")
    expect(e("link")).to_have_attribute("href", "vivarium.html?eye=4")
    e("slide").press("End")
    status(3, 67)
    expect(e("event")).to_have_text("Now Pip pushes away.")
    expect(e("effect")).to_contain_text("50°")
    e("take").click()
    status(0, 0)
    expect(e("event")).to_have_text("The arrow turns 50°.")
    e("take").click()
    status(3, 67)
    e("how").locator("summary").click()
    expect(e("raw")).to_contain_text("6 lit directions")
    expect(e("body")).to_contain_text("turn")
    e("how").locator("summary").click()
    bounds = e("canvas").bounding_box()

    def point(x, y):
        return (
            bounds["x"] + bounds["width"] * x / 7.6,
            bounds["y"] + bounds["height"] * y / 4.8,
        )

    page.mouse.move(*point(2.64, 3.37))
    page.mouse.down()
    page.mouse.move(*point(3.37, 1.99), steps=6)
    page.mouse.up()
    status(0, 0)
    for i, w in enumerate(
        (1440, 1140, 1030, 968, 905, 881, 880, 730, 610, 550, 490, 430, 390, 360, 320)
    ):
        page.set_viewport_size({"width": w, "height": 830})
        for n in [0, 4, 12]:
            preset(n).click()
            assert page.evaluate("""()=>{
              const d=document.querySelector('#pd-eye'),c=document.querySelector('#eye-canvas')
              return d.scrollWidth<=d.clientWidth+1 && c.width>200 &&
                [...d.querySelectorAll('button,select,.eye-left,.eye-right,.eye-key,#eye-event')].every(t=>t.scrollWidth<=t.clientWidth+1)
              && document.documentElement.scrollWidth<=window.innerWidth
            }"""), (i, w, n)
    page.set_viewport_size({"width": 1330, "height": 965})
    e("now").click()
    status(2, 100)
    expect(e("event")).to_have_text("Pip can see the fruit.")
    e("take").click()
    expect(e("legend")).to_have_text("No strong push")
    page.keyboard.press("Escape")
    expect(p("eye")).to_be_hidden()
    expect(p("toggle")).to_have_accessible_name("Play")
    expect(p("clock")).to_contain_text("0:00")
    # Add another swimmer over the fruit's path, then inspect both bodies.
    page.locator('[data-do="hatch"]').click()
    p("stage").click(position={"x": 335, "y": 171})
    if p("toggle").inner_text() == "Pause":
        p("toggle").click()
    before = tape()
    p("look").click()
    expect(e("object").locator("option")).to_have_count(2)
    e("object").select_option(index=0)
    e("take").click()
    e("demo").click()
    status(0, 0)
    p("eye").locator(".eye-return").click()
    assert tape() == before, "Inspecting a copy changed the live recording"
    p("choose").click()
    expect(p("look")).to_be_enabled()
    name = p("name").text_content()
    p("look").click()
    expect(e("title")).to_have_text(f"What can {name} see?")
    page.keyboard.press("Escape")
    if homepage:
        page.goto(urljoin(base, "index.html?eye=4"), wait_until="networkidle")
        status(3, 4)
        page.keyboard.press("Escape")
        p("look").click()
        expect(e("title")).to_have_text("What can Pip see?")
    assert not errors, errors
    print(
        "Sight, steering, surface removal, two animals, saves, pointer and 15 widths passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8857/")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(viewport={"width": 1360, "height": 920}), args.base)
        browser.close()
