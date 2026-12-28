"""Browser smoke test using a temporary loopback server and a fresh Chrome profile."""

import argparse
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from playagents.studio import Studio, server


def exercise(page, url, folder):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error.stack)))
    page.on(
        "response",
        lambda res: errors.append(str(res.status)) if res.status >= 400 else None,
    )
    page.set_default_timeout(60000)
    page.goto(url)
    page.wait_for_selector("#runs option", state="attached")
    page.wait_for_function(
        "document.querySelector('#connection').textContent==='Connected'"
    )
    assert page.locator("#runs").input_value() == "sample"

    def state(status):
        page.wait_for_function(
            "s=>document.querySelector('#status').dataset.phase===s", arg=status
        )

    def start(game, algo, blocks):
        before = page.locator("#runs").input_value()
        page.select_option("#game", game)
        page.select_option("#algo", algo)
        page.fill("#updates", str(blocks))
        page.fill("#seed", "19")
        page.click("#start")
        page.wait_for_function(
            "id=>document.querySelector('#runs').value!==id", arg=before
        )

    def snap(name):
        slider = page.locator("#tick")
        slider.fill(str(int(slider.get_attribute("max")) * 2 // 3))
        page.screenshot(path=folder / (name + ".png"), full_page=True)
        assert not errors, errors
        print(name, page.locator("#value").inner_text(), flush=True)

    snap("sample")
    start("racing", "sac", 120)
    page.click("#hold")
    state("paused")
    snap("pause")
    original = page.locator("#runs").input_value()
    page.fill("#extra", "18")
    page.click("#resume")
    state("complete")
    assert page.locator("#compare").input_value() == original
    page.select_option("#track", "1")
    snap("racing")
    for name in ("PyTorch", "ONNX", "Report", "Checkpoint", "Replay"):
        with page.expect_download() as download:
            page.locator("#files a").get_by_text(name, exact=True).click()
        file = folder / download.value.suggested_filename
        download.value.save_as(file)
        assert file.stat().st_size > 0
    for game, algo in (("formation", "ppo"), ("pursuit", "a2c"), ("catch", "ppo")):
        start(game, algo, 40)
        state("complete")
        snap(game)
    start("racing", "sac", 200)
    page.click("#cancel")
    state("cancelled")
    page.select_option("#runs", value="sample")
    page.set_viewport_size({"width": 390, "height": 844})
    snap("mobile")
    for width in (320, 360, 390, 680, 768, 820, 1024, 1440):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth") <= width
    page.context.set_offline(True)
    page.goto(file.resolve().as_uri())
    snap("offline")
    assert page.locator("#settings").is_hidden()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        output = args.output or Path(temp) / "captures"
        output.mkdir(parents=True, exist_ok=True)
        with (
            server(Studio(Path(temp) / "runs"), 0) as http,
            sync_playwright() as engine,
        ):
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                browser = engine.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": 1390, "height": 965})
                exercise(page, f"http://127.0.0.1:{http.server_port}/", output)
                browser.close()
            finally:
                http.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
