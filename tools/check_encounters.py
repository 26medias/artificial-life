"""Check the illustrated choices and their links to the underlying measurements."""

import shutil
import sys

from playwright.sync_api import expect, sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8738/"
CASES = {
    "brain": {
        "never": "The warning helped.",
        "first": "One move wasn’t enough.",
        "aim": "A good start, then a bite.",
        "rush": "Both got away.",
        "gap": "A late warning.",
    },
    "nursery": {
        "leave": "No descendants left.",
        "rich": "Seven descendants alive.",
        "swap": "Gone by step 142.",
        "stop": "Nobody survived.",
    },
    "colony": {
        "coral": "The warning helped.",
        "blue": "The warning backfired.",
    },
    "conditioning": {
        "remember": "Clover dodged the bite.",
        "forget": "Bitten a second time.",
        "safe": "Clover kept eating.",
        "fast": "Too fast for Clover.",
    },
    "reversal": {
        "update": "Clover learned the switch.",
        "freeze": "Two bites in a row.",
        "doubt": "The first bite comes later.",
        "network": "A score changed the chase.",
    },
    "routes": {
        "berry": "Three hops to the berry.",
        "star": "Two hops to the star.",
        "short": "Six hops, no berry.",
        "same": "Still missing the berry.",
    },
    "vision": {
        "approach": "The float touched Dot.",
        "retreat": "The float moved away.",
        "miss": "It slipped past.",
        "edge": "The eye missed a hit.",
    },
    "aperture": {
        "auto": "Only the small one hit.",
        "center": "One view, two outcomes.",
        "other": "A move that told Dot little.",
        "ordinary": "This brain stayed put.",
    },
    "witness": {
        "visible": "Moss refused the berry.",
        "other": "Moss ate it safely.",
        "constant": "Moss ate it and got hurt.",
        "erase": "Moss ate it and got hurt.",
    },
    "returns": {
        "straight": "Both went left.",
        "turn": "Both chose correctly.",
        "blind": "One choice for both.",
        "swap": "Both turned the wrong way.",
    },
}


def test_scene(page, name, outcomes):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(BASE + name + ".html", wait_until="networkidle")
    at = page.locator
    expect(at("h1")).to_have_count(1)
    slider = at(".ec-play input")
    toggle = at(".ec-toggle")
    expect(slider).to_be_enabled()
    expect(toggle).to_have_accessible_name("Play")
    slider.press("End")
    expect(at(".ec-current h2")).to_have_text(next(iter(outcomes.values())))
    toggle.click()
    expect(toggle).to_have_accessible_name("Pause")
    toggle.click()
    expect(toggle).to_have_accessible_name("Play")
    slider.press("Home")
    if name == "nursery":
        expect(at(".trace-life option")).to_have_count(2)
        at(".ec-view").click()
        expect(at(".trace-life select")).to_have_value("1")
        expect(at(".trace-life p")).to_contain_text("Still alive.")
        slider.press("End")
        expect(at(".trace-life p")).to_contain_text("Died of injuries on step 38.")
        at(".trace-life select").select_option("14")
        expect(at(".trace-life p")).to_contain_text("One connection changed.")
        expect(at(".trace-life p")).to_contain_text("Ran out of energy on step 30.")
        slider.press("Home")
        expect(at(".trace-life select")).to_have_value("0")
    for w in (1240, 1024, 912, 820, 667, 390, 320):
        page.set_viewport_size({"width": w, "height": 875})
        for key, result in outcomes.items():
            button = at(f'[data-setting="{key}"]')
            button.click()
            expect(button).to_have_attribute("aria-pressed", "true")
            expect(at(".ec-current h2")).to_have_text(result)
            if name == "brain":
                rates = {
                    "never": "24.9%",
                    "first": "25.7%",
                    "aim": "26.3%",
                    "rush": "50.8%",
                    "gap": "34.2%",
                }
                expect(at("#all-fixed")).to_have_text("58.6%")
                expect(at("#all-var")).to_have_text(rates[key])
                expect(at("#pip-var")).to_have_text(
                    "90.2%" if key == "rush" else "0.0%"
                )
            if name == "nursery":
                expect(at(".trace-life option")).to_have_count(
                    {"leave": 7, "rich": 31, "swap": 17, "stop": 6}[key]
                )
                expect(at("#tree-pair")).to_have_attribute(
                    "href", f"nursery.html?family={key}#measurements"
                )
            if name == "colony":
                expect(at(".birth-evidence .rate strong")).to_have_text(
                    ["15.29%", "5.64%"] if key == "coral" else ["5.59%", "8.21%"]
                )
                for item in ("empty", "copy"):
                    expect(at("#birth-" + item)).to_have_attribute(
                        "href", f"colony.html?start={item}&danger={key}#measurements"
                    )
            if name == "conditioning":
                expect(at("#mode")).to_have_value(
                    "amnesia" if key == "forget" else "full"
                )
                expect(at("#pace")).to_have_value("1.5" if key == "fast" else "1")
                assert page.evaluate("trial") == (2 if key == "safe" else 1)
                assert page.evaluate("states.at(-1).hit") == (key in {"forget", "fast"})
            if name == "reversal":
                expect(at("#pair")).to_have_value("6")
                expect(at("#model")).to_have_value("mean")
                if key == "network":
                    expect(at("#ec-body")).to_contain_text("2% to 99%")
            if name == "routes":
                rule = "immediate" if key == "short" else "plan"
                refill = {"star": "Move 2", "berry": "Move 3"}.get(key, "No refill")
                expect(at("#policy")).to_have_value(rule)
                expect(at(f"#results [data-value={rule}] strong")).to_have_text(refill)
                expect(at("#match")).to_contain_text(
                    "site 6" if key == "same" else "site 17"
                )
            if name == "vision":
                expect(at("#angle")).to_have_value("0" if key == "edge" else "42")
                path = "approach" if key == "edge" else key
                expect(at(f'[data-path="{path}"]')).to_have_attribute(
                    "aria-pressed", "true"
                )
                expected = {
                    "approach": "61.7%",
                    "retreat": "0.8%",
                    "miss": "7.9%",
                    "edge": "4.1%",
                }
                expect(at("#history")).to_have_text(expected[key])
            if name == "aperture":
                pos = {"auto": 1, "center": 0, "other": 3, "ordinary": 0}
                expect(at(f'[data-action="{pos[key]}"]')).to_have_attribute(
                    "aria-pressed", "true"
                )
                expect(at("#effect")).to_contain_text(
                    "2 rays differ" if key == "auto" else "still match"
                )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
                name,
                w,
                key,
            )
            assert at(".ec-view").evaluate("c=>c.clientWidth>250 && c.height>225")
    at(".ec-restart").click()
    expect(slider).to_have_value("0")
    assert at("#watch").get_attribute("data-phase") == "0"
    if name == "witness":
        expect(at("#arm")).to_have_value("erase")
        expect(at("#choices strong")).to_have_text(
            ["A · Opened (+1)", "B · Opened (−1)"]
        )
    if name == "returns":
        expect(at("#change")).to_have_value("exchange")
        expect(at("#answer")).to_have_text("Both reached the other site first.")
    at(".ec-links a").first.click()
    expect(at("#measurements")).to_be_attached()
    assert page.url.endswith("#measurements")
    if name == "brain":
        at('[data-tick="13"]').click()
        motor = at('[data-part="motor"]')
        expect(motor).to_contain_text("45% down left")
        expect(at("#part-name")).to_contain_text("150°")
        at("#without").click()
        expect(motor).to_contain_text("59% right")
        expect(at('[data-part="book"]')).to_contain_text("Bite hidden")
        at(".raw summary").click()
        expect(at("#raw-content tbody")).to_have_count(4)
        expect(at("#raw-content table").first.locator("td").nth(2)).to_have_text(
            "0.909"
        )
        expect(at("#raw-content table").first.locator("td").nth(3)).to_have_text(
            "0.000"
        )
        for width in (1240, 912, 750, 600, 390, 320):
            page.set_viewport_size({"width": width, "height": 890})
            for key in ("eye", "book", "pool", "body", "motor"):
                part = at(f'[data-part="{key}"]')
                part.click()
                expect(part).to_have_attribute("aria-pressed", "true")
                expect(at("#explanation")).not_to_be_empty()
                assert page.evaluate(
                    "document.documentElement.scrollWidth<=innerWidth"
                ), (width, key)
        at('[data-tick="1"]').click()
        expect(motor).to_contain_text("47% left")
        at("#with").click()
        expect(motor).to_contain_text("83% left")
        at("#brain-step").press("End")
        expect(at("#at")).to_have_text("39")
        at("#next-part").click()
        expect(at('[data-part="body"]')).to_have_attribute("aria-pressed", "true")
        page.goto(
            BASE + "brain.html?use=rush&step=4&part=eye&warning=off#measurements",
            wait_until="networkidle",
        )
        expect(at('[data-setting="rush"]')).to_have_attribute("aria-pressed", "true")
        expect(at("#without")).to_have_attribute("aria-pressed", "true")
        expect(at('[data-part="eye"]')).to_have_attribute("aria-pressed", "true")
        expect(at("#at")).to_have_text("4")
    if name == "nursery":
        for key in outcomes:
            at(f'[data-setting="{key}"]').click()
            with page.expect_popup() as popup:
                at("#tree-pair").click()
            branch = popup.value
            control = branch.locator
            expect(control("#tick")).to_have_text("Step 32")
            expect(control("#pause")).to_have_text("Play")
            expect(control("#familyCount")).to_contain_text("Unchanged 3 · Yours 3")
            expect(control("#supply")).to_have_value(
                {"stop": "0", "rich": "3"}.get(key, "2")
            )
            assert control("#reversed").is_checked() == (key == "swap")
            control("#step").click()
            expect(control("#tick")).to_have_text("Step 33")
            branch.close()
    if name == "colony":
        expect(at("#who")).to_have_value("36")
        expect(at("#action-note")).to_contain_text("Pebble")
        for memory, expected in [("empty", 0), ("copy", 1)]:
            with page.expect_popup() as new:
                at("#birth-" + memory).click()
            branch = new.value
            expect(branch.locator("#danger")).to_contain_text("blue")
            assert branch.evaluate("world.tick") == 240
            assert branch.evaluate("active().memory.last") == (1 if expected else None)
            branch.evaluate("()=>{for(let i=0;i<34;i++)E.tick(world,models);update()}")
            assert branch.evaluate("active().bites") == expected
            branch.close()
    if name == "routes":
        page.goto(BASE + "routes.html?need=1")
        expect(at('[data-setting="star"]')).to_have_attribute("aria-pressed", "true")
        expect(at("#need button").last).to_have_attribute("aria-pressed", "true")
    if name in {"conditioning", "reversal"}:
        term = "seed" if name == "conditioning" else "gru"
        at(f'a[href="glossary.html#{term}"]').click()
        expect(at(f"#{term}:target")).to_be_in_viewport()
    assert not errors, errors
    print(name, len(outcomes), "decisions, playback, details and layouts passed")


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        expect.set_options(timeout=15000)
        for name, options in CASES.items():
            p = browser.new_page(
                viewport={"width": 1240, "height": 850}, reduced_motion="reduce"
            )
            test_scene(p, name, options)
            p.close()
        browser.close()
