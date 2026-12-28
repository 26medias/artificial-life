"""Optional browser check for playback, controls and safe local file import."""

import json
import re
import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8703/inspect.html"
out = Path("runs/inspector")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = b.new_page(viewport={"width": 1370, "height": 950})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(12000)
    page.goto(url, wait_until="networkidle")
    expect(page.locator("#tick")).to_have_text("Tick 144")
    catalog = json.loads(Path("docs/records/catalog.json").read_text())
    expect(page.locator("#recording option")).to_have_count(len(catalog))
    expect(page.locator(".world")).to_have_count(2)
    print(page.locator(".measures").all_text_contents())
    page.screenshot(path=out / "desktop.png", full_page=True)
    page.locator(".world").first.click(position={"x": 140, "y": 190})
    expect(page.locator(".body").first).to_contain_text("Motor request")
    page.locator("#trails").uncheck()
    page.locator("#previous").click()
    expect(page.locator("#tick")).to_have_text("Tick 143")
    page.locator("#next").click()
    page.locator("#play").click()
    page.wait_for_function("Number(document.querySelector('#cursor').value) > 145")
    page.locator("#play").click()
    page.locator("#cursor").evaluate(
        "(el)=>{el.value=0;el.dispatchEvent(new Event('input'))}"
    )
    expect(page.locator("#tick")).to_have_text("Tick 0")
    assert len(set(page.locator(".measures").all_text_contents())) == 1
    page.select_option("#recording", "pursued-3011.json")
    expect(page.locator("#tick")).to_have_text("Tick 144")
    with page.expect_download() as dl:
        page.locator("#save").click()
    dl.value.save_as(out / "pair.json")
    pair = json.loads((out / "pair.json").read_text())
    assert pair["name"].endswith("3011")
    assert pair["panels"][0]["frames"][112][3]
    page.set_input_files(
        "#import", {"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"}
    )
    expect(page.locator("#error")).to_be_visible()
    page.set_input_files("#import", out / "pair.json")
    expect(page.locator("#error")).to_be_hidden()
    expect(page.locator("#recording")).to_have_value("local")
    page.select_option("#recording", "scrambled-3037.json")
    expect(page.locator("#definitions")).to_be_visible()
    page.locator("#trails").check()
    page.select_option("#focus", "9")
    for width in (360, 420, 760, 1080):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        if width == 420:
            page.screenshot(path=out / "phone.png", full_page=True)
    page.set_viewport_size({"width": 1370, "height": 950})
    page.goto(url + "?record=encounter-contact-503.json", wait_until="networkidle")
    expect(page.locator("#tick")).to_have_text("Tick 20")
    expect(page.locator(".body").first).to_contain_text("Recall")
    page.locator("#landmarks").get_by_text("First outcome").click()
    expect(page.locator("#tick")).to_have_text("Tick 6")
    page.locator("#landmarks").get_by_text("New approach").click()
    expect(page.locator("#tick")).to_have_text("Tick 14")
    assert (
        page.locator(".measures").first.inner_text()
        != page.locator(".measures").last.inner_text()
    )
    page.select_option("#metric", "1")
    page.locator("#landmarks").get_by_text("Response").click()
    page.screenshot(path=out / "contact.png", full_page=True)
    page.select_option("#recording", "encounter-novel-503.json")
    expect(page.locator("#note")).to_contain_text("different material")
    page.locator("#definitions summary").click()
    expect(page.locator("#guide")).to_be_visible()
    expect(page.locator("#movement")).not_to_be_visible()
    for width in (360, 420, 760, 1080):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        if width == 420:
            page.screenshot(path=out / "mobile-contact.png", full_page=True)
    page.set_viewport_size({"width": 1370, "height": 950})
    page.goto(url + "?record=community-503.json", wait_until="networkidle")
    expect(page.locator("#tick")).to_have_text("Tick 300")
    page.select_option("#focus", "9")
    family = page.locator(".family").first
    family.get_by_text("First frame").click()
    expect(page.locator("#tick")).to_have_text("Tick 25")
    expect(page.locator(".body").first).to_contain_text("Used 0")
    family.get_by_text("Parent #3").click()
    expect(page.locator("#focus")).to_have_value("3")
    page.screenshot(path=out / "ancestry.png", full_page=True)
    family.locator("select").select_option("9")
    expect(page.locator("#focus")).to_have_value("9")
    expect(page.locator("#tick")).to_have_text("Tick 25")
    for width in (360, 420, 760, 1080):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        if width == 420:
            page.screenshot(path=out / "mobile-ancestry.png", full_page=True)
    for name in ("priors-clustered-503.json", "motion-fast-601.json"):
        if any(e["file"] == name for e in catalog):
            page.select_option("#recording", name)
            expect(page.locator("#tick")).to_have_text("Tick 20")
            expect(page.locator(".family").first).not_to_be_visible()
    page.select_option("#recording", "pursuit-fast-503.json")
    expect(page.locator("#tick")).to_have_text("Tick 19")
    expect(page.locator("#focus")).to_have_value("0")
    page.locator("#landmarks").get_by_text("Feedback").click()
    expect(page.locator("#tick")).to_have_text("Tick 7")
    expect(page.locator(".body").first).to_contain_text("Feedback -1")
    expect(page.locator(".body").last).to_contain_text("Feedback 1")
    page.select_option("#focus", "1")
    expect(page.locator(".body").last).to_contain_text("Wait 12")
    page.locator("#landmarks").get_by_text("Pump ready").click()
    expect(page.locator(".body").last).to_contain_text("Wait 0")
    page.select_option("#focus", "0")
    page.screenshot(path=out / "pursuit.png", full_page=True)
    for width in (360, 420, 760, 1080):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1370, "height": 950})
    page.select_option("#recording", "motor-reversal.json")
    expect(page.locator("#tick")).to_have_text("Tick 352")
    expect(page.locator("#field-mode")).to_have_value("map")
    expect(page.locator("#field-title")).to_have_text("Available stock")
    expect(page.locator(".body").last).to_contain_text("Mount (°) 180")
    expect(page.locator(".scale")).to_be_visible()

    def canvases():
        return page.locator(".world").evaluate_all("xs=>xs.map(x=>x.toDataURL())")

    maps = canvases()
    assert maps[0] != maps[1]
    page.screenshot(path=out / "field.png", full_page=True)
    page.select_option("#field-mode", "probes")
    expect(page.locator(".world").first).to_have_attribute(
        "aria-label", re.compile("Center then clockwise")
    )
    assert canvases() != maps
    page.locator("#landmarks").get_by_text("Motor turns").click()
    expect(page.locator("#tick")).to_have_text("Tick 320")
    before = canvases()
    assert before[0] == before[1]
    page.locator("#next").click()
    assert len(set(canvases())) == 2
    for width in (360, 420, 760, 1080):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        if width == 420:
            page.screenshot(path=out / "mobile-receptors.png", full_page=True)
    page.select_option("#field-mode", "off")
    expect(page.locator(".scale")).not_to_be_visible()
    page.select_option("#recording", "motor-retention.json")
    expect(page.locator("#field-mode")).to_have_value("map")
    expect(page.locator(".measures").last).to_contain_text("99.000")
    page.select_option("#recording", "motor-regulated.json")
    expect(page.locator("#tick")).to_have_text("Tick 332")
    expect(page.locator(".body").last).to_contain_text("Pool 2")
    expect(page.locator("#metric option").first).to_have_text("Kept (%)")
    assert len(set(page.locator(".measures").all_text_contents())) == 2
    page.screenshot(path=out / "regulation.png", full_page=True)
    page.locator("#landmarks").get_by_text("Motor turns").click()
    expect(page.locator("#tick")).to_have_text("Tick 320")
    assert len(set(page.locator(".measures").all_text_contents())) == 1
    page.select_option("#recording", "exchange-sensing.json")
    expect(page.locator("#tick")).to_have_text("Tick 1")
    expect(page.locator("#field-mode option")).to_have_count(9)
    expect(page.locator("#focus")).to_have_value("0")
    assert len(set(page.locator(".measures").all_text_contents())) == 2
    page.screenshot(path=out / "exchange.png", full_page=True)
    page.select_option("#field-mode", "probes")
    assert len(set(canvases())) == 1
    page.select_option("#field-mode", label="Relative motion X")
    expect(page.locator("#field-low")).to_have_text("-0.2")
    expect(page.locator(".world").first).to_have_attribute(
        "aria-label", re.compile("Relative motion X. Clockwise")
    )
    assert len(set(canvases())) == 1
    page.locator("#landmarks").get_by_text("First different choice").click()
    expect(page.locator("#tick")).to_have_text("Tick 4")
    page.select_option("#field-mode", label="Scent")
    expect(page.locator(".world").first).to_have_attribute(
        "aria-label", re.compile("Scent. Center then clockwise")
    )
    original = canvases()
    page.select_option("#focus", "3")
    expect(page.locator(".metric-owner").first).to_have_text("Measurements for body 0")
    assert canvases() != original
    for width in (360, 420, 760, 1080):
        page.set_viewport_size({"width": width, "height": 870})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        if width == 420:
            page.screenshot(path=out / "small-scent.png", full_page=True)
    page.select_option("#focus", "0")
    page.locator("#landmarks").get_by_text("1,024").click()
    assert len(set(canvases())) == 2
    page.select_option("#recording", "motor-regulated.json")
    expect(page.locator("#field-mode option")).to_have_count(3)
    expect(page.locator("#field-mode")).to_have_value("map")
    page.select_option("#recording", "resemblance-frequent.json")
    expect(page.locator("#tick")).to_have_text("Tick 32")
    expect(page.locator("#field-mode option")).to_have_count(10)
    page.locator("#landmarks").get_by_text("Third surface").click()
    expect(page.locator("#tick")).to_have_text("Tick 28")
    page.select_option("#field-mode", label="Recall by bearing")
    assert len(set(canvases())) == 2
    expect(page.locator("#bearing option")).to_have_count(33)
    scene = page.locator(".world").first
    rect = scene.bounding_box()
    radius = min(rect["width"], rect["height"]) * 0.34
    scene.click(position={"x": rect["width"] / 2 + radius, "y": rect["height"] / 2})
    expect(page.locator("#bearing")).to_have_value("0")
    expect(page.locator(".reading").first).to_contain_text("0.81169")
    expect(page.locator(".reading").last).to_contain_text("0.00000")
    page.screenshot(path=out / "resemblance.png", full_page=True)
    page.select_option("#field-mode", label="Surface 6")
    expect(page.locator("#bearing")).to_have_value("0")
    page.select_option("#bearing", "8")
    expect(page.locator(".reading").last).to_contain_text("90°")
    expect(page.locator(".world").first).to_have_attribute(
        "aria-label", re.compile("Surface 6. Clockwise")
    )
    assert len(set(canvases())) == 2
    page.set_viewport_size({"width": 360, "height": 820})
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.select_option("#recording", "resemblance-rare.json")
    expect(page.locator("#tick")).to_have_text("Tick 32")
    expect(page.locator("#bearing-control")).to_be_hidden()
    page.select_option("#field-mode", label="Surface 6")
    expect(page.locator("#bearing")).to_have_value("")
    assert len(set(canvases())) == 1
    page.select_option("#recording", "optics-short.json")
    expect(page.locator("#tick")).to_have_text("Tick 50")
    expect(page.locator("#optics-control")).to_be_visible()
    expect(page.locator("#project")).to_be_checked()
    expect(page.locator("#field-mode")).to_have_value("ring-0")
    expect(page.locator(".body").first).to_contain_text("Pursuer #0")
    expect(page.locator("#bearing option")).to_have_count(25)
    page.select_option("#bearing", "23")
    expect(page.locator(".reading").first).to_contain_text("345°")
    expect(page.locator(".reading").first).to_contain_text("-1.20471")
    prior = canvases()
    page.locator("#project").uncheck()
    assert canvases() != prior
    page.locator("#project").check()
    page.locator("#landmarks").get_by_text("First choices").click()
    page.select_option("#focus", label="Traveler #0")
    page.select_option("#bearing", "2")
    expect(page.locator(".reading").first).to_contain_text("0.14417")
    expect(page.locator(".reading").last).to_contain_text("0.00000")
    expect(page.locator(".body").last).to_contain_text("Hits 0")
    expect(page.locator(".body").first).to_contain_text("Hits 5")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.locator("#project").uncheck()
    scene = page.locator(".world").first
    rect = scene.bounding_box()
    scene.click(position={"x": rect["width"] * 0.84, "y": rect["height"] / 2})
    expect(page.locator("#bearing")).to_have_value("0")
    page.locator("#project").check()
    page.select_option("#field-mode", "off")
    expect(page.locator("#optics-control")).to_be_hidden()
    page.select_option("#recording", "optics-long.json")
    expect(page.locator("#tick")).to_have_text("Tick 1")
    expect(page.locator(".body").first).to_contain_text("Reach 1.65")
    page.select_option("#recording", "grazing-transfer.json")
    expect(page.locator("#tick")).to_have_text("Tick 96")
    expect(page.locator("#field-mode")).to_have_value("map")
    expect(page.locator("#optics-control")).to_be_hidden()
    expect(page.locator(".world").first).to_have_attribute(
        "aria-label", re.compile("Clockwise from the body's heading")
    )
    page.select_option("#field-mode", "probes")
    expect(page.locator("#bearing option")).to_have_count(25)
    page.select_option("#bearing", "0")
    expect(page.locator(".reading").first).to_contain_text("0.99743")
    page.select_option("#field-mode", "ring-0")
    expect(page.locator(".reading").first).to_contain_text("0.00619")
    expect(page.locator(".reading").last).to_contain_text("1.00000")
    expect(page.locator("#field-help")).to_contain_text("0° ahead")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.select_option("#recording", "succession-mixed.json")
    expect(page.locator("#tick")).to_have_text("Tick 384")
    page.select_option("#focus", label="Sighted #14")
    family = page.locator(".family").first
    family.get_by_text("First frame").click()
    expect(page.locator("#tick")).to_have_text("Tick 64")
    expect(page.locator(".body").first).to_contain_text("Parent Sighted #11")
    family.get_by_text("Parent Sighted #11").click()
    expect(page.locator("#focus")).to_have_value("22")
    family.locator("select").select_option("28")
    expect(page.locator("#focus")).to_have_value("28")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.select_option("#recording", "anticipation-cues.json")
    expect(page.locator("#tick")).to_have_text("Tick 44")
    expect(page.locator("#field-help")).to_contain_text("0° right")
    expect(page.locator("#bearing option")).to_have_count(33)
    page.select_option("#bearing", "24")
    expect(page.locator(".reading").first).to_contain_text("270°")
    expect(page.locator(".reading").first).to_contain_text("0.85042")
    expect(page.locator(".reading").last).to_contain_text("-0.94763")
    page.select_option("#recording", "anticipation-swap.json")
    expect(page.locator("#landmarks")).to_contain_text("Score exchange")
    page.select_option("#bearing", "24")
    expect(page.locator(".reading").last).to_contain_text("-0.31545")
    page.locator("#previous").click()
    expect(page.locator("#tick")).to_have_text("Tick 43")
    assert len(set(page.locator(".body").all_text_contents())) == 1
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.select_option("#recording", "free-3001.json")
    expect(page.locator("#optics-control")).to_be_hidden()
    expect(page.locator("#field-controls")).not_to_be_visible()
    assert not errors, errors
    b.close()
