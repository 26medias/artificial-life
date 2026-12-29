"""Exercise both starting scenes, one-way visibility, timing, and live state."""

import argparse
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base, *, homepage=True):
    page.emulate_media(reduced_motion="reduce")
    page.set_default_timeout(17000)
    errors = []
    page.on("pageerror", lambda x: errors.append(str(x)))
    page.on("console", lambda x: errors.append(x.text) if x.type == "error" else None)
    url = urljoin(base, "vivarium.html")

    def c(s):
        return page.locator("#chase-" + s)

    def eye(s):
        return page.locator("#eye-" + s)

    def position(n):
        return page.locator(f'[data-chase="{n}"]')

    def result(left, right):
        expect(c("left")).to_have_text(left)
        expect(c("right")).to_have_text(right)
        assert not errors, errors

    def tape():
        page.locator("#pd-settings").click()
        with page.expect_download() as download:
            page.locator("#pd-save").click()
        tape = download.value.path().read_bytes()
        page.keyboard.press("Escape")
        return tape

    page.goto(url + "?chase=12", wait_until="networkidle")
    expect(eye("chase")).to_have_attribute("aria-pressed", "true")
    result("Both safe", "Pip bitten")
    expect(c("why")).to_contain_text("stroke 4")
    expect(c("why")).to_contain_text("stroke 15")
    c("move").press("Home")
    result("Charging", "Charging")
    for _ in range(4):
        c("move").press("ArrowRight")
    expect(c("result")).to_have_text("Pip changes course.")
    c("move").press("End")
    c("hide").check()
    result("Both safe", "Both safe")
    expect(eye("link")).to_have_attribute("href", "vivarium.html?chase=12&hidden=1")
    c("next").click()
    result("Moss bitten", "Both safe")
    expect(c("hide")).not_to_be_checked()
    expect(eye("link")).to_have_attribute("href", "vivarium.html?chase=4&case=46135")
    position(12).click()
    result("Both safe", "Moss bitten")
    c("hide").press("Space")
    result("Moss bitten", "Moss bitten")
    c("hide").uncheck()
    c("move").press("Home")
    result("Aiming", "Aiming")
    c("move").press("End")
    c("next").click()
    result("Both safe", "Pip bitten")
    widths = (
        1440,
        1140,
        1030,
        968,
        905,
        881,
        880,
        730,
        611,
        610,
        550,
        490,
        430,
        390,
        360,
        320,
    )
    for i, w in enumerate(widths):
        page.set_viewport_size({"width": w, "height": 830})
        for n in [0, 4, 12]:
            position(n).click()
            if n == 12:
                result("Both safe", "Pip bitten")
            else:
                result("Moss bitten", "Moss bitten")
            assert page.evaluate("""()=>{
              const d=document.querySelector('#pd-eye');
              return d.scrollWidth<=d.clientWidth+1 &&
                 [...d.querySelectorAll('button,#chase figcaption,#chase .eye-water')].every(t=>t.scrollWidth<=t.clientWidth+1) &&
                 [...d.querySelectorAll('#chase canvas')].every(t=>t.width>200&&t.getContext('2d').getImageData(0,0,t.width,t.height).data.some(x=>x>0)) &&
                 document.documentElement.scrollWidth<=innerWidth&&!/undefined|NaN|Infinity|null/.test(d.innerText);
            }"""), (i, w, n)
    page.set_viewport_size({"width": 1340, "height": 900})
    eye("demo").click()
    expect(eye("score")).to_have_text("67%")
    eye("next").click()
    result("Both safe", "Pip bitten")
    eye("now").click()
    expect(eye("title")).to_have_text("What can Pip see?")
    page.keyboard.press("Escape")
    before = tape()
    page.locator("#pd-look").click()
    eye("chase").click()
    c("next").click()
    c("play").click()
    expect(c("play")).to_have_text("Pause")
    c("play").click()
    expect(c("play")).to_have_text("Play")
    page.keyboard.press("Escape")
    assert tape() == before, "Opening two other ponds changed the recording"
    page.goto(url + "?chase=4&case=46135&move=15", wait_until="networkidle")
    result("Moss bitten", "Charging")
    c("how").locator("summary").click()
    expect(c("setup")).to_contain_text("46135")
    c("more").locator("summary").click()
    expect(c("counts")).to_contain_text("256 ponds")
    cards = page.locator(".chase-cases button")

    def groups(expected):
        assert page.locator(".chase-cases button b").all_text_contents() == [
            str(n) for n in expected
        ]
        assert sum(expected) == 256
        for i, n in enumerate(expected):
            assert cards.nth(i).is_disabled() == (n == 0)

    groups([4, 1, 0, 251])
    c("swap").click()
    result("Moss bitten", "Pip bitten")
    expect(eye("link")).to_have_attribute(
        "href", "vivarium.html?chase=0&case=46002&net=B"
    )
    c("more").locator("summary").click()
    groups([3, 0, 81, 172])
    cards.nth(2).click()
    expect(eye("where")).to_contain_text("46003")
    result("Moss bitten", "Pip bitten")
    c("more").locator("summary").click()
    c("start").select_option("4")
    groups([104, 10, 69, 73])
    c("start").select_option("-12")
    c("vision").select_option("hidden")
    c("brain").select_option("F")
    page.set_viewport_size({"width": 320, "height": 720})
    assert page.evaluate("""()=>{
        const d=document.querySelector('#pd-eye')
        return d.scrollWidth<=d.clientWidth+1 &&
          [...d.querySelectorAll('#chase-more b, #chase-more button')].every(t=>t.scrollWidth<=t.clientWidth+1)
    }""")
    cards.nth(3).click()
    expect(eye("where")).to_contain_text("Brain F")
    expect(c("hide")).to_be_checked()
    link = eye("link").get_attribute("href")
    assert "chase=-12" in link and "net=F" in link and "hidden=1" in link
    matched = (c("left").text_content(), c("right").text_content())
    page.goto(urljoin(base, link), wait_until="networkidle")
    result(*matched)
    eye("demo").click()
    expect(eye("score")).to_have_text("67%")
    page.set_viewport_size({"width": 1340, "height": 900})
    page.emulate_media(reduced_motion="no-preference")
    page.goto(
        urljoin(base, "index.html" if homepage else "vivarium.html") + "?chase=12",
        wait_until="networkidle",
    )
    expect(c("play")).to_have_text("Pause")
    expect(c("play")).to_have_text("Replay", timeout=15000)
    result("Both safe", "Pip bitten")
    page.keyboard.press("Escape")
    expect(page.locator("#pd-eye")).to_be_hidden()
    assert not errors, errors
    print(
        "Paired chases, memory and visibility, timing, live saves and 16 widths passed",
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
