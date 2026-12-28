"""Optional end-to-end checks with Playwright and Chrome. Pass the live site URL to test deployment."""

import json
import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else Path("docs/colony.html").resolve().as_uri()
Path("runs").mkdir(exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = b.new_page(viewport={"width": 1320, "height": 950})
    page.set_default_timeout(9000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url, wait_until="networkidle")
    page.locator("#pause").click()
    assert page.locator("#pause").get_attribute("aria-label") == "Play"
    page.locator("#step").click()
    page.select_option("#layer", "vision")
    page.evaluate(
        """()=>{for(let i=0;i<92;i++)E.tick(world,models);selected=world.agents.find(a=>a.bites)?.id||1;update()}"""
    )
    print(page.locator("#day").inner_text(), page.locator("#identity").inner_text())
    page.locator(".colony").screenshot(path="runs/colony-check.png")
    with page.expect_download() as info:
        page.locator("#save").click()
    info.value.save_as("runs/restore-me.json")
    state = json.loads(Path("runs/restore-me.json").read_text())
    assert state["tick"] > 90
    page.locator("#flip").click()
    assert page.locator("#danger").inner_text().endswith("blue")
    page.select_option("#memory", "binary")
    page.locator("#freeze").check()
    page.locator("#diet").click()
    page.locator("#zoom").click()
    page.select_option("#layer", "scent")
    page.locator("#new").click()
    page.locator("#worldSeed").fill("276")
    page.locator("button[type=submit]").click()
    assert "276" in page.locator("#seed").inner_text()
    page.set_input_files("#upload", "runs/restore-me.json")
    page.wait_for_function(
        'document.querySelector("#message").textContent.startsWith("World restored")'
    )
    assert (
        page.evaluate("JSON.stringify(world)")
        == Path("runs/restore-me.json").read_text()
    )
    page.locator("#rates button").last.click()
    page.wait_for_function("start => world.tick > start", arg=state["tick"])
    page.locator("#pause").click()
    assert page.evaluate("world.tick") > state["tick"]
    page.locator("[data-tool=food]").click()
    page.locator("#water").click(position={"x": 90, "y": 140})
    page.locator('nav a[href="reversal.html"]').click()
    page.wait_for_selector("#curve polyline")
    page.screenshot(path="runs/reversal-check.png", full_page=True)
    assert "22.23%" in page.locator("#numbers").inner_text()
    page.select_option("#regime", "stable")
    page.select_option("#model", "cost4-seed2")
    page.select_option("#metric", "safe_food")
    page.get_by_text("Coral bite", exact=True).click()
    assert "Coral bite" in page.locator("#sequence").inner_text()
    page.locator('a[href="conditioning.html"]').click()
    page.wait_for_selector("#runs button")
    trial = page.locator('[data-trial="1"]')
    trial.click()
    expect(trial).to_have_attribute("aria-pressed", "true")
    page.locator("#scrub").evaluate(
        "e=>{e.value=32;e.dispatchEvent(new Event('input'))}"
    )
    expect(page.locator("#play")).to_have_attribute("aria-label", "Play")
    expect(page.locator("#event")).to_have_text("Unhurt")
    page.set_viewport_size({"width": 375, "height": 830})
    page.goto(url)
    expect(page.locator("#day")).to_contain_text("Day")
    print(
        "Mobile",
        page.evaluate("document.documentElement.scrollWidth"),
        page.locator("#message").inner_text(),
    )
    assert page.evaluate("document.documentElement.scrollWidth") <= 375
    assert not errors, errors
    b.close()
