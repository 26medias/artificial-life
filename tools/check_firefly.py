"""Repeat a player visit, change hunger, and verify a live sting."""

import argparse
import shutil
from urllib.parse import urljoin

from playwright.sync_api import expect, sync_playwright


def check(page, base):
    def box(name):
        return page.locator("#pd-" + name)

    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if msg.type == "error" else None
    )
    page.emulate_media(reduced_motion="reduce")
    page.goto(urljoin(base, "vivarium.html?firefly=1"), wait_until="networkidle")
    expect(box("lights")).to_be_visible()
    expect(box("fedResult")).to_contain_text("Met at")
    expect(box("stungResult")).to_have_text("No contact")
    expect(box("lightOutcome")).to_contain_text("Only the swimmer")
    for w, h in (
        (1366, 768),
        (1240, 710),
        (820, 990),
        (636, 820),
        (390, 844),
        (320, 640),
    ):
        page.set_viewport_size({"width": w, "height": h})
        assert box("lights").evaluate("e=>e.scrollWidth<=e.clientWidth"), w
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
    box("lightEnergy").select_option("22")
    expect(box("stungResult")).to_contain_text("Met at")
    expect(box("lightOutcome")).to_contain_text("0.58 s earlier")
    for arm in "ABCDEFG":
        box("lightBrain").select_option(arm)
        page.wait_for_function("!document.querySelector('#pd-lightPlay').disabled")
        expect(box("fedResult")).to_contain_text("Met at")
        if arm in ("A", "D"):
            expect(box("stungResult")).to_contain_text("Met at")
        if arm == "B":
            expect(box("stungResult")).to_have_text("No contact")
    box("lightBrain").select_option("Pip")
    box("lightAppearance").select_option("new")
    expect(box("lightOutcome")).to_contain_text("Both reached")
    box("lightEnergy").select_option("65")
    expect(box("fedResult")).to_have_text("No contact")
    box("lightAppearance").select_option("hidden")
    expect(box("lightOutcome")).to_contain_text("Neither reached")
    expect(box("stungResult")).to_have_text("No contact")
    box("lightReset").click()
    box("lightTime").press("Home")
    expect(box("stungResult")).to_have_text("0.0 s")
    box("lightPlay").click()
    expect(box("lightPlay")).to_have_text("Pause")
    page.wait_for_function("document.querySelector('#pd-lightTime').valueAsNumber>1")
    box("lightPlay").click()
    expect(box("lightPlay")).to_have_text("Play")
    box("fed").click()
    expect(box("lightOutcome")).to_contain_text("farther away")
    box("stung").press("ArrowLeft")
    expect(box("lightOutcome")).not_to_contain_text("farther away")
    box("lights").locator(".pd-bottom button").click()
    expect(box("toggle")).to_have_text("Play")
    expect(box("clock")).to_contain_text("0:00")
    expect(box("give")).to_have_attribute("aria-pressed", "true")
    box("sting").click()
    expect(box("hint")).to_contain_text("hurts")
    pos = box("stage").evaluate("""c => PondArt.place(c,{x:1.82,y:2.64})""")
    box("stage").click(position=pos)
    expect(box("event")).to_contain_text("hurts")
    box("toggle").click()
    expect(box("event")).to_contain_text("You stung")
    expect(box("give")).to_have_attribute("aria-pressed", "true")
    expect(
        box("contacts").locator("div").filter(has_text="Your firefly")
    ).to_contain_text("Hurts")
    box("toggle").click()
    box("history").click()
    expect(box("timeline")).to_contain_text("stung Pip")
    page.keyboard.press("Escape")
    box("compareLight").click()
    expect(box("fedResult")).to_contain_text("Met at")
    page.keyboard.press("Escape")
    expect(
        box("contacts").locator("div").filter(has_text="Your firefly")
    ).to_contain_text("Hurts")
    assert not errors, errors
    print(
        "Live firefly, separate histories, energy, appearance, memory, replay and phone controls passed"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8703/")
    args = parser.parse_args()
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=shutil.which("google-chrome"))
        check(b.new_page(), args.base)
        b.close()
