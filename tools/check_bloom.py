"""Play the two bodies, check one-decision branches and switch shores."""

import argparse
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if msg.type == "error" else None
    )
    page.emulate_media(reduced_motion="reduce")
    page.goto(urljoin(base, "bloom.html?step=5#fork"), wait_until="networkidle")
    expect(page.locator("#fork")).to_be_in_viewport()
    expect(page.locator("#original")).to_contain_text("starved at 14")
    expect(page.locator("#altered")).to_contain_text("alive at 48")
    expect(page.locator("#thought")).to_contain_text("97.75% to 7.56%")
    page.locator("#later").click()
    expect(page.locator("#altered")).to_contain_text("starved at 13")
    page.locator("#earlier").click()
    page.locator("#jump").click()
    expect(page.locator("#root .receipt")).to_contain_text("1.25")
    expect(page.locator("#stride .receipt")).to_contain_text("5 harm")
    page.locator("#step").evaluate(
        "(e)=>{e.value=14;e.dispatchEvent(new Event('input'))}"
    )
    expect(page.locator("#root .energy b")).to_have_text("0")
    expect(page.locator("#root .health b")).to_have_text("12")
    page.locator("#peek").click()
    expect(page.locator("#fork")).to_be_in_viewport()
    expect(page.locator("#future")).to_contain_text("step 5")
    page.locator("#which").select_option("1")
    expect(page.locator("#when")).to_contain_text("Walking")
    page.locator("#sample").click()
    expect(page.locator("#when")).to_contain_text("Step 6")
    page.locator("#linkDecision").click()
    expect(page.locator("#decisionStep")).to_have_value("6")
    page.reload(wait_until="networkidle")
    expect(page.locator("#when")).to_contain_text("Shore 3 · Walking · Step 6")
    page.locator("#jump").click()
    page.locator('[data-mode="blocked"]').click()
    page.locator("#forward").click()
    expect(page.locator("#root .receipt")).to_contain_text("Arm 2")
    page.locator('[data-mode="full"]').click()
    page.locator("#forward").click()
    expect(page.locator("#root .receipt")).to_contain_text("Arm 4 · 5")
    page.locator('[data-mode="ordinary"]').click()
    page.locator("#shore").select_option("2")
    assert "shore=2" in page.url
    page.locator("#step").evaluate(
        "(e)=>{e.value=48;e.dispatchEvent(new Event('input'))}"
    )
    expect(page.locator("#stride .receipt")).to_contain_text("12")
    expect(page.locator("#story")).to_contain_text("rooted copy")
    page.locator("#restart").click()
    expect(page.locator("#stepName")).to_have_text("Step 1")
    page.locator("#play").click()
    page.wait_for_function("document.querySelector('#step').valueAsNumber>=2")
    page.locator("#play").click()
    expect(page.locator("#play")).to_have_text("Play")
    page.locator("#back").click()
    page.locator("#shore").select_option("3")
    expect(page.locator("#stepName")).to_have_text("Step 4")
    for w in (1280, 913, 768, 655, 430, 360, 320):
        page.set_viewport_size({"width": w, "height": 850})
        page.wait_for_timeout(80)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        assert page.evaluate("""Array.from(document.querySelectorAll('.twins canvas')).every(c=>
          c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(n=>n>0))""")
    page.evaluate("""() => {
     const select = document.getElementById('shore');
     for(let n=0;n<select.options.length;n++) {
       select.value=String(n+1);select.dispatchEvent(new Event('change'));
       const t = document.getElementById('step');
       t.value=t.max;t.dispatchEvent(new Event('input'));
       if(/NaN|undefined|Infinity/.test(document.querySelector('main').innerText)) throw Error(n);
       if(document.documentElement.scrollWidth>innerWidth) throw Error('overflow on '+n);
     }
    }""")
    assert not errors, errors
    print("Two bodies, 16 shores, three settings and the one-step change passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8703/")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(browser.new_page(), args.base)
        browser.close()
