"""Optional UI acceptance check. Needs Playwright and Chromium."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import os, json

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=os.getenv("CHROME"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1200, "height": 1080}, offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if msg.type == "error" else None
    )
    page.goto(Path("figures/01_transfer_protocol.svg").resolve().as_uri())
    page.locator("svg").screenshot(path="../protocol.png")
    page.goto(Path("demo/index.html").resolve().as_uri())
    page.screenshot(path="../browser.png", full_page=True)
    for k, v in zip("nmbts", ["LSTM", "mmd", "100", "X", "W"]):
        page.select_option("#" + k, v)
        assert page.input_value("#" + k) == v
    assert page.locator("polyline").count() == 3
    page.locator('[data-st="ET"]').click()
    assert "Electricity → Traffic" in page.inner_text("#title")
    page.select_option("#b", "1")
    assert page.locator("button").count() == 8
    page.select_option("#m", "zero")
    assert page.locator("button.active").inner_text() == page.inner_text("#gain")
    page.set_viewport_size(dict(width=390, height=890))
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    print(
        json.dumps(
            dict(
                browser=b.version,
                offline=True,
                controls=5,
                matrix=True,
                console_errors=errors,
            )
        )
    )
    b.close()
