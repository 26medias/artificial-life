"""Exercise the interactive world, intervention controls and save files in Chrome."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8713/vivarium.html"
OUT = Path("runs/vivarium-check")
OUT.mkdir(exist_ok=True, parents=True)


def checkpoint(page, name):
    with page.expect_download() as info:
        page.locator("#save").click()
    path = OUT / (name + ".json")
    info.value.save_as(path)
    return json.loads(path.read_bytes())


def ready(page):
    expect(page.locator("#waiting")).to_be_hidden()
    expect(page.locator("#main")).to_have_attribute("aria-busy", "false")


def frame(page, name):
    page.wait_for_timeout(180)
    page.screenshot(path=OUT / (name + ".png"), full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name


def steps(page, start, end):
    for i in range(start + 1, end + 1):
        page.locator("#step").click()
        expect(page.locator("#tick")).to_have_text(f"Step {i}")


def green_icons(page):
    # Legend and habitat use the very same texture function. Sample its
    # center, including after changing the cost of contact in one copy.
    return page.locator("#legend canvas").evaluate_all(
        """icons => icons.map(c => {
            const [red, green] = c.getContext('2d')
              .getImageData(c.width/2,c.height/2,1,1).data;
            return green > red;
        })"""
    )


def decision(page, name, *, visiting=False):
    at = page.locator
    at("#probe").click()
    expect(at("#probeBody")).to_be_visible()
    expect(at("#realMoves .chosen")).to_have_count(1)
    expect(at("#alteredMoves .chosen")).to_have_count(1)
    if visiting:
        expect(at("#change")).to_have_value("scene")
        expect(at("#moveEffect")).to_contain_text("out of sight")
        at("#change").select_option("repaint")
        expect(at("#moveEffect")).to_contain_text("out of sight")
        expect(at("#change option[value=recall]")).to_have_text("Restore recall")
    else:
        expect(at("#change")).to_have_value("still")
        expect(at("#moveEffect")).to_contain_text("66.1%")
        expect(at("#realMove")).to_contain_text("Down left")
        at("#change").select_option("inherited")
        expect(at("#moveEffect")).to_contain_text("unchanged")
        at("#change").select_option("signals")
        expect(at("#alteredMove")).to_contain_text("Left")
        at("#change").select_option("recall")
        expect(at("#moveEffect")).to_contain_text("25.7%")
    with page.expect_download() as info:
        at("#exportDecision").click()
    path = OUT / (name + "-decision.json")
    info.value.save_as(path)
    replay = subprocess.check_output(["node", "examples/decision.cjs", path], text=True)
    assert ("scene" in replay) == visiting
    if not visiting:
        assert "66.12%" in replay and "25.67%" in replay
    assert at("#probeDialog").evaluate("el=>el.scrollWidth<=el.clientWidth")
    at("#probeDialog").screenshot(path=OUT / (name + "-probe.png"))
    at("#probeDialog .close").click()
    expect(at("#pause")).to_have_text("Play")
    return json.loads(path.read_bytes())


def check(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(15000)
    at = page.locator
    page.goto(URL + "?seed=31415&brain=197011&paused=1", wait_until="networkidle")
    ready(page)
    expect(at("#tick")).to_have_text("Step 0")
    expect(at("#count")).to_have_text("12")
    expect(at("#pause")).to_have_text("Play")
    expect(at("#identity")).to_have_text("Creature #1")
    at("#next").click()
    expect(at("#identity")).to_have_text("Creature #2")
    at("#prev").click()
    steps(page, 0, 6)
    first = checkpoint(page, "six")
    assert first["current"]["tick"] == 6 and first["control"] is None
    assert green_icons(page) == first["current"]["safe"]
    forecast = decision(page, "six")
    assert checkpoint(page, "same-six") == first
    at("#probe").click()
    at("#takeStep").click()
    expect(at("#tick")).to_have_text("Step 7")
    live = checkpoint(page, "seven")["current"]["bodies"]
    body = next(b for b in live if b and b["id"] == 1)
    assert body["lastAction"] == forecast["prediction"]["action"]
    at("#file").set_input_files(OUT / "six.json")
    expect(at("#tick")).to_have_text("Step 6")
    frame(page, "initial")
    for k in ("family", "signals", "memory"):
        at(f'[data-tab="{k}"]').click()
        expect(at("#" + k)).to_be_visible()
    at("#zoom").click()
    expect(at("#zoom")).to_have_attribute("aria-pressed", "true")
    at("[data-layer=attention]").click()
    frame(page, "follow")
    at("[data-layer=lineage]").click()
    at("#fork").click()
    expect(at("#reference")).to_be_visible()
    steps(page, 6, 8)
    pair = checkpoint(page, "paired")
    assert pair["current"] == pair["control"] and pair["origin"] == first["current"]
    at("#supply").press("Home")
    expect(at("#supplyValue")).to_have_text("Off")
    at("#mutation").click()
    at("#recall").click()
    at("#reversed").click()
    at("[data-tool=visit]").click()
    at("[data-coat='1']").click()
    at("[data-mode=injury]").click()
    at("#habitat").press("ArrowUp")
    expect(at("#guest")).to_be_visible()
    at("#habitat").click(position={"x": 60, "y": 70})
    steps(page, 8, 11)
    edited = checkpoint(page, "edited")
    a, b = edited["current"], edited["control"]
    assert a["tick"] == b["tick"] == 11
    assert a["reversed"] and not b["reversed"]
    assert green_icons(page) == [not safe for safe in a["safe"]]
    assert a["supply"] == 0 and b["supply"] == 2
    assert not a["mutation"] and not a["recall"]
    assert a["visitor"]["mode"] == "injury" and a["visitor"]["appearance"] == 1
    assert a["visitor"]["x"] != 2.6 and not b["visitor"]["active"]
    assert a["visitor"]["to"] is not None
    probe = decision(page, "visit", visiting=True)
    assert probe["alternate"] is not None
    assert checkpoint(page, "same-edited") == edited
    frame(page, "visit")
    at("[data-finish=retry]").click()
    expect(at("#tick")).to_have_text("Step 6")
    steps(page, 6, 11)
    retried = checkpoint(page, "retry")
    assert retried["current"] == retried["control"] == b
    at("#choose").click()
    at("[data-finish=control]").click()
    expect(at("#reference")).to_be_hidden()
    at("#file").set_input_files(OUT / "edited.json")
    expect(at("#reference")).to_be_visible()
    ready(page)
    assert checkpoint(page, "restored") == edited
    steps(page, 11, 12)
    frame(page, "branch")
    at("#choose").click()
    at("[data-finish=keep]").click()
    expect(at("#reference")).to_be_hidden()
    at("#help").click()
    expect(at("#guideDialog")).to_be_visible()
    at("#guideDialog .close").click()
    at("[data-tool=plant]").click()
    at("#habitat").click(position={"x": 121, "y": 110})
    expect(at("#log li").first).to_contain_text("safe meal")
    at("#new").click()
    at("#newSeed").fill("438")
    at("#newPolicy").select_option("197017")
    at("#newForm .primary").click()
    expect(at("#provenance")).to_contain_text("197017")
    ready(page)
    at("[data-rate='4']").click()
    expect(at("#tick")).to_have_text(re.compile(r"^Step [1-9]"))
    at("#pause").click()
    expect(at("#pause")).to_have_text("Play")
    before = checkpoint(page, "second")
    assert before["current"]["seed"] == 438
    at("#file").set_input_files(
        {
            "name": "broken.json",
            "mimeType": "application/json",
            "buffer": b'{"current":{"policy":197017}}',
        }
    )
    expect(at("#toast")).to_contain_text("Invalid")
    assert checkpoint(page, "unchanged") == before
    for w, h in (
        (1920, 1080),
        (1120, 768),
        (1024, 768),
        (820, 980),
        (390, 840),
        (320, 730),
    ):
        page.set_viewport_size({"width": w, "height": h})
        frame(page, "responsive-" + str(w))
        assert at("#habitat").bounding_box()["width"] > 260
        if w <= 390:
            at("#probe").click()
            expect(at("#probeBody")).to_be_visible()
            assert at("#probeDialog").evaluate("el=>el.scrollWidth<=el.clientWidth")
            at("#change").select_option("still")
            at("#probeDialog").screenshot(path=OUT / f"probe-{w}.png")
            at("#probeDialog").press("Escape")
    at("#fork").click()
    expect(at("#reference")).to_be_visible()
    frame(page, "small-branch")
    expect(at("#control")).to_be_visible()
    assert not errors, errors
    print("Fork, edits, visitor, replay, persistence and responsive layout passed", URL)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        expect.set_options(timeout=20000)
        check(browser.new_page(viewport={"width": 1440, "height": 900}))
        browser.close()
