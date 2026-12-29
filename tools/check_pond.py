"""Watch the live opening, replay the bite and intervene in a browser."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

OUT = Path("runs/pond-check")
OUT.mkdir(exist_ok=True, parents=True)


def picture(page, name):
    page.wait_for_timeout(150)
    page.screenshot(path=OUT / (name + ".png"))
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), name


def save(page, name):
    page.locator("#pd-settings").click()
    with page.expect_download() as waiting:
        page.locator("#pd-save").click()
    path = OUT / (name + ".json")
    waiting.value.save_as(path)
    page.keyboard.press("Escape")
    return json.loads(path.read_text())


def check(page, base):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(18000)
    p = lambda name: page.locator("#pd-" + name)  # noqa: E731
    page.goto(base + "vivarium.html?still=1", wait_until="networkidle")
    expect(p("progress")).to_be_hidden()
    expect(page.locator(".pd-how")).to_be_visible()
    expect(p("event")).to_have_text("Pip is hungry.")
    expect(p("contacts")).to_contain_text("Unknown")
    expect(p("toggle")).to_have_accessible_name("Play")
    picture(page, "ready")
    p("explain").click()
    expect(p("guide")).to_be_visible()
    page.keyboard.press("Escape")
    p("settings").click()
    p("speed").select_option("5")
    page.keyboard.press("Escape")
    p("toggle").click()
    expect(p("contacts")).to_contain_text("Gives energy")
    expect(p("contacts")).to_contain_text("Hurts")
    expect(p("test")).to_be_visible()
    p("toggle").click()
    expect(p("event")).to_have_text("Pip got away.")
    picture(page, "returned")
    before = save(page, "first")
    p("test").click()
    expect(p("trial")).to_be_visible()
    expect(p("a")).to_have_text("Escaped")
    expect(p("b")).to_have_text("Bitten")
    expect(p("conclusion")).to_contain_text("Only the swimmer")
    for w, h in [(1366, 768), (1280, 720), (390, 844), (320, 640)]:
        page.set_viewport_size({"width": w, "height": h})
        picture(page, f"compare-{w}")
        assert p("trial").evaluate("e=>e.scrollWidth<=e.clientWidth")
    p("scrub").press("Home")
    expect(p("a")).to_have_text("")
    p("scrub").press("End")
    expect(p("a")).to_have_text("Escaped")
    p("with").click(position={"x": 35, "y": 35})
    expect(p("when")).to_have_text("New attack")
    expect(p("original")).to_be_enabled()
    p("original").click()
    expect(p("when")).to_contain_text("Replay")
    p("trial").locator(".pd-bottom button").click()
    assert before == save(page, "after"), "replay modified the living pond"
    p("settings").click()
    p("speed").select_option("1")
    p("weather").uncheck()
    p("trace").check()
    p("recall").uncheck()
    page.keyboard.press("Escape")
    expect(p("recallOn")).to_be_visible()
    p("recallOn").click()
    canvas = p("stage")
    canvas.focus()
    canvas.press("ArrowDown")
    canvas.press("Enter")
    page.locator("[data-do=hatch]").click()
    canvas.click(position={"x": 62, "y": 108})
    expect(p("name")).to_have_text("Moss")
    p("choose").click()
    expect(p("name")).to_have_text("Pip")
    page.locator("[data-do=light]").click()
    canvas.click(position={"x": 250, "y": 88})
    page.locator("[data-do=hunter]").click()
    canvas.click(position={"x": 178, "y": 117})
    p("history").click()
    expect(p("census")).to_contain_text("2 alive")
    page.keyboard.press("Escape")
    edited = save(page, "changed")
    assert [a["type"] for a in edited["actions"]] == [
        "weather",
        "recall",
        "recall",
        "fruit",
        "hatch",
        "light",
        "dark",
        "hunter",
    ]
    p("reset").click()
    p("settings").click()
    p("file").set_input_files(OUT / "changed.json")
    expect(p("menu")).to_be_hidden()
    expect(p("toggle")).to_have_accessible_name("Play")
    assert edited == save(page, "restored")
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator(".pd-how")).to_be_visible()
    picture(page, "restored")
    p("toggle").click()
    expect(p("clock")).to_contain_text("Live")
    page.goto(
        base + "vivarium.html?seed=31415&brain=197011&paused=1",
        wait_until="networkidle",
    )
    expect(page.locator("#identity")).to_have_text("Creature #1")
    assert "/nursery.html?" in page.url
    assert not errors, errors
    print("Pond, paired replay, inputs, journal, saves and old links passed", base)


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8731/"
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        expect.set_options(timeout=18000)
        check(browser.new_page(viewport={"width": 1350, "height": 856}), base)
        browser.close()
