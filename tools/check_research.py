"""Check index filtering and open a specific decision in the full inspector."""

import json
import shutil
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8703/"
out = Path("runs/research")
out.mkdir(exist_ok=True, parents=True)
studies = Path("docs/index.html").read_text().count('class="study"')
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
    page = browser.new_page(viewport={"width": 1340, "height": 980})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(18000)
    expect.set_options(timeout=18000)
    page.goto(url, wait_until="networkidle")
    expect(page.locator(".pd-how")).to_have_attribute("href", "anatomy.html")
    expect(page.locator(".purpose a[href='anatomy.html']")).to_be_visible()
    expect(page.locator("#tick")).to_have_text("Tick 144")
    expect(page.locator(".try canvas")).to_have_count(9)
    expect(page.locator(".lineage-feature canvas")).to_be_visible()
    expect(page.locator(".forest-feature img")).to_be_visible()
    expect(page.locator(".forest-feature a[href='again.html']")).to_be_visible()
    expect(page.locator("#study-123 a[href='vivarium.html?family=Dew']")).to_have_count(1)
    expect(page.locator("#study-122 a[href='vivarium.html?chase=12']")).to_have_count(1)
    expect(page.locator("#study-121 a[href='vivarium.html?eye=0']")).to_have_count(1)
    expect(page.locator("#study-120 a[href='brain.html#signals']")).to_have_count(1)
    expect(page.locator("#study-119 a[href='brain.html#training']")).to_have_count(1)
    expect(page.locator("#study-118 a[href='again.html']")).to_have_count(1)
    expect(page.locator("#study-117 a[href='detour.html']")).to_have_count(1)
    expect(page.locator("#study-116 a[href='lineage.html#families']")).to_have_count(1)
    assert page.locator(".try canvas").evaluate_all(
        """xs=>xs.every(c=>c.getContext("2d").getImageData(0,0,c.width,c.height)
                  .data.some(x=>x>0))"""
    )
    expect(page.locator("#moment-title")).to_contain_text("direction")
    expect(page.locator(".extra").first).to_contain_text("widths")
    page.locator("#replay-pair").click()
    page.wait_for_function("document.querySelector('#frame').valueAsNumber<50")
    page.locator("#run").click()
    page.locator("#frame").evaluate(
        "(e)=>{e.value=144;e.dispatchEvent(new Event('input'))}"
    )
    expect(page.locator("#tick")).to_have_text("Tick 144")
    expect(page.locator("#count")).to_have_text(f"{studies} studies")
    expect(page.locator(".library-helper a")).to_have_attribute("href", "glossary.html")
    page.locator("#search").fill("navigation")
    expect(page.locator("#study-94")).to_be_visible()
    expect(page.locator("#study-108")).to_be_visible()
    expect(page.locator("#study-111")).to_be_visible()
    page.locator("#clear").click()
    page.screenshot(path=out / "desktop.png")
    page.locator("#run").click()
    page.wait_for_function("document.querySelector('#frame').valueAsNumber>146")
    page.locator("#run").click()
    page.locator("#search").fill("Flocking")
    expect(page.locator("#study-6")).to_be_visible()
    expect(page.locator("#study-18")).to_be_visible()
    expect(page.locator("#study-65")).to_be_visible()
    expect(page.locator("#study-75")).to_be_visible()
    expect(page.locator("#study-12")).to_be_hidden()
    page.locator("#topic").select_option(label="Internal signals")
    expect(page.locator("#study-6")).to_be_hidden()
    page.locator("#clear").click()
    page.locator("#search").fill("endocrine")
    expect(page.locator("#study-120")).to_be_visible()
    page.locator("#clear").click()
    page.locator("#search").fill("fear")
    expect(page.locator("#study-77")).to_be_visible()
    page.locator("#study-9 summary").click()
    expect(page.locator("#study-9 .sources")).to_be_visible()
    page.locator("#search").fill("xyznoresults")
    expect(page.locator("#count")).to_have_text("No matching studies")
    page.locator("#clear").click()
    for button in page.locator("[data-path]").all():
        ids = button.get_attribute("data-studies").split()
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#path-note")).to_be_visible()
        expect(page.locator("#count")).to_have_text(f"{len(ids)} studies")
        shown = page.locator(".study:not([hidden])")
        assert shown.evaluate_all("rows => rows.map(e => e.id.slice(6))") == ids
        expect(page.locator(".study[open]")).to_have_count(len(ids))
    page.reload()
    expect(page.locator('[data-path="senses"]')).to_have_attribute(
        "aria-pressed", "true"
    )
    page.locator("#search").fill("injury")
    expect(page.locator("#path-note")).to_be_hidden()
    expect(page.locator("#study-9")).to_be_visible()
    assert "path=" not in page.url
    page.locator("#clear").click()
    expect(page.locator(".study").first).to_have_id(
        max(
            page.locator(".study").evaluate_all("rows => rows.map(e => e.id)"),
            key=lambda item: int(item[6:]),
        )
    )
    page.goto(url + "?path=flocking#studies")
    page.set_viewport_size({"width": 320, "height": 850})
    expect(page.locator("#study-65 .sources")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") <= 320
    page.screenshot(path=out / "path.png")
    page.locator("#clear").click()
    expect(page.locator("#count")).to_have_text(f"{studies} studies")
    for width, key, file, tick in (
        (1340, "contact", "encounter-contact-503", 14),
        (390, "memory", "community-503", 279),
        (320, "motion", "free-3001", 0),
    ):
        page.set_viewport_size({"width": width, "height": 940})
        page.goto(url)
        expect(page.locator(".pd-how")).to_be_visible()
        page.locator(f'[data-trial="{key}"]').click()
        expect(page.locator(f'[data-trial="{key}"]')).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(page.locator("#run")).to_be_enabled()
        page.locator("#frame").evaluate(
            "(e,n)=>{e.value=n;e.dispatchEvent(new Event('input'))}", tick
        )
        expect(page.locator("#tick")).to_have_text(f"Tick {tick}")
        expect(page.locator("#inspect")).to_have_attribute(
            "href", f"inspect.html?record={file}.json&tick={tick}"
        )
        frames = json.loads(Path(f"docs/records/{file}.json").read_text())["panels"]
        for i, panel in enumerate(frames):
            v = panel["frames"][tick][1][int(key == "memory")]
            expect(page.locator(".measurement strong").nth(i)).to_have_text(f"{v:.2f}")
        page.screenshot(path=out / f"{key}.png")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.locator("#inspect").click()
        expect(page.locator("#tick")).to_have_text(f"Tick {tick}")
        expect(page.locator("#recording")).to_have_value(file + ".json")
        page.select_option("#recording", "pursued-3011.json")
        expect(page.locator("#tick")).to_have_text("Tick 144")
        assert "tick=" not in page.url
        print("Ready", key, width, tick)
    page.goto(url + "?q=flocking#study-9")
    expect(page.locator("#study-9 .sources")).to_be_visible()
    expect(page.locator("#study-9")).to_have_attribute("open", "")
    page.locator('footer a[href="colony.html"]').click()
    expect(page.locator("#day")).to_contain_text("Day")
    for width in (1280, 320):
        page.set_viewport_size({"width": width, "height": 920})
        page.goto(url + "glossary.html", wait_until="networkidle")
        size = Path("docs/glossary.html").read_text().count("<dt>")
        expect(page.locator("#matches")).to_have_text(f"{size} definitions")
        page.screenshot(path=out / f"glossary-{width}.png")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        search = page.locator("#query")
        search.fill("RL")
        expect(page.locator("#matches")).to_have_text("1 definition")
        expect(page.locator("dt:visible")).to_contain_text("Reinforcement learning")
        search.fill("memory")
        page.reload()
        expect(page.locator("#query")).to_have_value("memory")
        expect(page.locator("#brains-and-memory")).to_be_visible()
        search.fill("xyznoresults")
        expect(page.locator("#matches")).to_contain_text("No matches")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        page.locator("#reset").click()
        expect(page.locator("#matches")).to_have_text(f"{size} definitions")
        page.locator('aside a[href="#experiments"]').click()
        assert page.url.endswith("#experiments")
    assert not errors, errors
    browser.close()
