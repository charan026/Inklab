"""Run against a live InkLab server. Requires the optional Playwright package."""

import json
import math
import os
import shutil

from playwright.sync_api import expect, sync_playwright


def check(page):
    page.goto(os.getenv("INKLAB_URL", "http://127.0.0.1:8000/"))
    expect(page.locator("#winner")).to_have_text("7", timeout=60000)
    expect(page.locator(".heat canvas")).to_have_count(3)
    page.click("#clear")
    expect(page.locator("#winner")).to_have_text("–")
    box = page.locator("#drawing").bounding_box()
    mouse = page.mouse
    for step in range(61):
        t = math.pi * 2 * step / 60
        mouse.move(
            box["x"] + box["width"] * (0.50 + 0.13 * math.cos(t)),
            box["y"] + box["height"] * (0.50 + 0.32 * math.sin(t)),
        )
        if step == 0:
            mouse.down()
    mouse.up()
    expect(page.locator("#winner")).to_have_text("0")
    page.click("#eraser")
    mouse.click(box["x"] + box["width"] * 0.63, box["y"] + box["height"] / 2)
    page.click("#undo")
    expect(page.locator("#winner")).to_have_text("0")
    page.click("#shuffle")
    page.locator("#samples button").first.click()
    expect(page.locator("#samples .selected")).to_have_count(1)
    page.click('[data-tab="neighbors"]')
    expect(page.locator(".thumb")).to_have_count(6)
    page.click('[data-tab="stress"]')
    expect(page.locator(".thumb")).to_have_count(7)
    page.click(".ask")
    page.get_by_text("How stable is it?").click()
    expect(page.locator(".reply")).to_contain_text("Rotation test")
    page.keyboard.press("Escape")
    page.click('nav a[href="#benchmarks"]')
    page.locator("#threshold").fill("99")
    expect(page.locator("output")).to_have_text("99%")
    page.click("#reset-policy")
    expect(page.locator("output")).to_have_text("90%")
    page.locator("#matrix-model").select_option("vit")
    page.locator("#cases-list button").first.click()
    expect(page.locator("#review")).to_contain_text("Incorrect")
    with page.expect_download() as download:
        page.click("#export")
    run = json.loads(download.value.path().read_text())
    assert run["label"] != run["ensemble"]["digit"]
    page.click('nav a[href="#pipeline"]')
    expect(page.locator(".step")).to_have_count(6)
    page.click("#guide")
    expect(page.locator("#help")).to_be_visible()
    page.click("#help .close")
    for width in (320, 390, 768, 940, 1024, 1440):
        page.set_viewport_size({"width": width, "height": 900})
        for section in ("playground", "benchmarks", "pipeline"):
            page.click(f'nav a[href="#{section}"]')
            expect(page.locator("#" + section)).to_be_visible()
            assert page.evaluate("document.body.scrollWidth") <= width, (width, section)


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        check(page)
        browser.close()
        assert not errors, errors
        print("Browser checks passed")
