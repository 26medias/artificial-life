"""Check the birth records, paired family replays and a restored six-minute life."""

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base, *, homepage=True, illustrate=False):
    expect.set_options(timeout=30000)
    page.set_default_timeout(30000)
    page.emulate_media(reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda e: errors.append(e.text) if e.type == "error" else None)
    url = urljoin(base, "vivarium.html")

    def p(key):
        return page.locator("#pd-" + key)

    def member(key):
        return page.locator(f'[data-swimmer="{key}"]')

    def capture(name, key):
        if not illustrate:
            return
        # Capture the resting view after the keyboard controls have been used.
        page.evaluate("document.activeElement.blur()")
        out = Path("results/firstborn")
        for folder, width, height in (("", 1400, 920), ("narrow", 410, 1800)):
            page.set_viewport_size({"width": width, "height": height})
            page.evaluate(
                "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
            )
            assert p(key).evaluate("d => d.scrollHeight <= d.clientHeight + 1")
            p(key).screenshot(path=out / folder / f"{name}.png", animations="disabled")

    def tape():
        p("settings").click()
        with page.expect_download() as download:
            p("save").click()
        data = json.loads(download.value.path().read_bytes())
        page.keyboard.press("Escape")
        return data

    def restore(data):
        p("settings").click()
        p("file").set_input_files(
            {
                "name": "pond.json",
                "mimeType": "application/json",
                "buffer": json.dumps(data).encode(),
            }
        )
        expect(p("menu")).to_be_hidden(timeout=75000)
        expect(p("toggle")).to_have_accessible_name("Play")

    def widths(key):
        for w, h in [
            (1440, 960),
            (1140, 760),
            (1004, 714),
            (861, 850),
            (768, 1024),
            (736, 880),
            (735, 880),
            (701, 900),
            (636, 855),
            (635, 855),
            (500, 900),
            (425, 884),
            (390, 844),
            (375, 655),
            (360, 640),
            (320, 568),
        ]:
            page.set_viewport_size({"width": w, "height": h})
            assert p(key).evaluate("""d=>d.scrollWidth<=d.clientWidth+1 &&
              !/undefined|NaN|Infinity/.test(d.innerText) &&
              [...d.querySelectorAll('button,td,th,canvas')].every(el=>el.scrollWidth<=el.clientWidth+1)
              && document.documentElement.scrollWidth<=innerWidth"""), (w, h, key)
        page.set_viewport_size({"width": 1400, "height": 920})

    def outcome(a, b):
        p("warn").click()
        expect(p("start")).to_be_enabled()
        p("scrub").press("End")
        expect(p("a")).to_have_text(a)
        expect(p("b")).to_have_text(b)
        assert not errors, errors

    page.set_viewport_size({"width": 1400, "height": 920})
    page.goto(url + "?family=Dew", wait_until="networkidle")
    expect(p("inherit")).to_have_text("What did Dew inherit?")
    expect(p("census")).to_contain_text("1:44 · 3 alive · 2 births")
    expect(member(3)).to_have_attribute("aria-pressed", "true")
    expect(p("traits").locator("td")).to_have_text(
        ["94.6%", "91.8%", "97.3%", "95.2%", "2", "0", "Yes", "None"]
    )
    expect(p("risk")).to_contain_text("already after Moss")
    expect(p("cases")).to_be_visible()
    capture("dew", "journal")
    widths("journal")
    outcome("Dew bitten", "Biter missed")
    expect(p("conclusion")).to_contain_text("1.5 seconds")
    expect(p("original")).to_be_hidden()
    widths("trial")
    p("scrub").press("Home")
    p("without").press("ArrowRight")
    expect(p("scrub")).to_have_value("1")
    p("start").click()
    expect(p("start")).to_have_accessible_name("Replay", timeout=15000)
    p("resume").click()
    expect(p("journal")).to_be_visible()
    member(2).click()
    expect(p("moments")).to_contain_text("First bite at 1:16")
    outcome("Moss bitten", "Biter missed")
    p("original").click()
    expect(p("scrub")).to_have_value("0")
    p("original").click()
    expect(p("scrub")).to_have_value("274")
    page.keyboard.press("Escape")
    member(1).click()
    expect(p("warn")).to_be_hidden()
    member(3).click()
    p("follow").click()
    expect(p("name")).to_have_text("Dew")
    before = tape()
    assert before == {
        "seed": 87,
        "policy": 197011,
        "actions": [],
        "tick": 1251,
        "format": "artificial-life/pond-tape/1",
    }
    # An ordinary personal memory test must work immediately after a birth replay.
    p("test").click()
    expect(p("question")).to_have_text("Did the memory help?")
    expect(p("start")).to_be_enabled()
    p("with").click(position={"x": 34, "y": 39})
    expect(p("when")).to_have_text("New attack")
    page.keyboard.press("Escape")
    assert tape() == before
    p("toggle").click()
    expect(p("contacts")).to_contain_text("Hurts")
    p("toggle").click()
    p("history").click()
    expect(p("moments")).to_contain_text("First bite at 1:45")
    expect(p("traits").locator("td").last).to_have_text("None")
    page.keyboard.press("Escape")

    page.goto(url + "?family=Moss&pond=47091", wait_until="networkidle")
    expect(p("which")).to_contain_text("47091")
    outcome("Moss bitten", "Pip bitten")
    expect(p("conclusion")).to_contain_text("from Moss to Pip")
    capture("transfer", "trial")
    widths("trial")
    page.goto(url + "?family=Moss&pond=47115&net=F", wait_until="networkidle")
    expect(p("which")).to_contain_text("Brain F")
    outcome("Biter missed", "Moss bitten")
    expect(p("conclusion")).to_contain_text("Everyone escapes without")
    widths("trial")
    page.keyboard.press("Escape")
    p("follow").click()
    other = tape()
    assert other["policy"] == 197071
    page.goto(url + "?still=1", wait_until="networkidle")
    p("history").click()
    expect(p("example")).to_be_visible()
    expect(p("list").locator("button")).to_have_count(1)
    page.keyboard.press("Escape")
    restore(other)
    assert tape() == other
    p("look").click()
    expect(page.locator("#eye-title")).to_have_text("What can Pip see?")
    page.locator("#eye-demo").click()
    page.locator('[data-eye="4"]').click()
    expect(page.locator("#eye-score")).to_have_text("4%")
    page.keyboard.press("Escape")
    assert tape() == other
    restore(before | {"tick": 4320})
    p("history").click()
    expect(p("list").locator("button")).to_have_count(8)
    expect(p("census")).to_contain_text("6 alive · 7 births · 2 died")
    member(1).click()
    expect(p("follow")).to_be_hidden()
    expect(p("moments")).to_contain_text("old age")
    member(3).click()
    expect(p("moments")).to_contain_text("First bite at 1:45")
    expect(p("traits").locator("td").last).to_have_text("None")
    widths("journal")
    if homepage:
        page.goto(urljoin(base, "index.html?family=Dew"), wait_until="networkidle")
        expect(p("inherit")).to_have_text("What did Dew inherit?")
        outcome("Dew bitten", "Biter missed")
    assert not errors, errors
    print(
        "Family tree, three outcomes, two networks, 16 widths, saved ponds and old age passed",
        base,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8857/")
    parser.add_argument("--illustrate", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(
            browser.new_page(
                viewport={"width": 1400, "height": 920},
                device_scale_factor=2 if args.illustrate else 1,
            ),
            args.base,
            illustrate=args.illustrate,
        )
        browser.close()
