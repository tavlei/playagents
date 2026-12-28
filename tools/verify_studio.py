"""Browser smoke test using a temporary loopback server and a fresh Chrome profile."""

import argparse
import json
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
    # Two replies taking longer than the poll period used to select the old
    # sample after a successful request. Keep the real network and delay
    # delivery in the browser to make the ordering reproducible.
    page.add_init_script("""
    const fetchOriginal = window.fetch.bind(window);
    let delayed = 0;
    window.fetch = async (path, options) => {
      const response = await fetchOriginal(path, options);
      if (path === "/imitate") delayed = 2;
      if (path === "/runs" && delayed > 0) {
        delayed--;
        await new Promise(resolve => setTimeout(resolve, 860));
      }
      return response;
    };
    """)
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
    page.click("#challenge")
    page.wait_for_selector('#duel[data-state="ready"]')
    page.click("#ignite")
    page.wait_for_selector('#duel[data-state="running"]')
    page.tap('[data-drive="out"]')
    page.wait_for_selector('#duel[data-state="finished"]')
    page.screenshot(path=folder / "finish.png")
    with page.expect_response("**/imitate") as request:
        page.click("#teach")
    assert request.value.ok, request.value.text()
    page.wait_for_function(
        "id=>document.querySelector('#runs').value===id", arg=request.value.json()
    )
    state("complete")
    assert page.locator("#compare").input_value() == "sample"
    assert page.locator("#details").inner_text().startswith("Behavior cloning")
    assert page.locator("#hold").is_hidden()
    assert page.locator("#resume").is_hidden()
    assert page.locator("#files").get_by_text("Ember drive").is_visible()
    snap("imitation")
    page.click("#challenge")
    assert "BC" in page.locator("#duelTrack").inner_text()
    page.keyboard.press("Escape")
    page.wait_for_selector("#duel", state="hidden")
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
    for name in ("PyTorch", "ONNX", "C# kit", "Report", "Checkpoint", "Replay"):
        with page.expect_download() as download:
            page.locator("#files a").get_by_text(name, exact=True).click()
        file = folder / download.value.suggested_filename
        download.value.save_as(file)
        assert file.stat().st_size > 0
    for game, algo in (("formation", "ppo"), ("pursuit", "a2c"), ("catch", "ppo")):
        start(game, algo, 40)
        state("complete")
        snap(game)
        assert page.locator("#challenge").is_hidden()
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
    # A downloaded file must remain playable with the network entirely off.
    page.click("#challenge")
    for width, height in (
        (320, 568),
        (390, 844),
        (568, 320),
        (844, 390),
        (768, 1024),
        (1440, 900),
        (1024, 768),
    ):
        page.set_viewport_size({"width": width, "height": height})
        assert page.locator("#duel").evaluate(
            "(d)=> d.scrollWidth===d.clientWidth && d.scrollHeight<=d.clientHeight+1"
        ), (width, height)
    page.click("#ignite")
    page.wait_for_selector('#duel[data-state="running"]')
    page.keyboard.down("ArrowLeft")
    page.wait_for_selector('[data-drive="out"].on')
    page.wait_for_function(
        "value=>document.querySelector('#raceClock').textContent!==value",
        arg=page.locator("#raceClock").inner_text(),
    )
    page.keyboard.up("ArrowLeft")
    page.keyboard.press("p")
    page.wait_for_selector('#duel[data-state="paused"]')
    page.click("#ignite")
    page.wait_for_selector('#duel[data-state="running"]')
    page.tap('[data-drive="in"]')
    page.wait_for_function(
        "parseFloat(document.querySelector('#raceClock').textContent)<14"
    )
    page.tap('[data-drive="brake"]')
    page.screenshot(path=folder / "drive.png")
    page.wait_for_selector('#duel[data-state="finished"]')
    assert page.locator("#teach").is_hidden()
    with page.expect_download() as download:
        page.click("#recording")
    file = folder / "drive.json"
    download.value.save_as(file)
    race = json.loads(file.read_text(encoding="utf8"))
    controls = race["actions"]
    assert race["format"] == "playagents.racing.v1" and len(controls) == 128
    assert any(a[0] > 0 for a in controls) and any(a[0] < 0 for a in controls)
    assert any(a[1] < 0 for a in controls)
    page.click("#nextTrack")
    page.wait_for_selector('#duel[data-state="ready"]')
    assert "Marina" in page.locator("#duelTrack").inner_text()
    page.click("#leave")
    assert not errors, errors
    print("Offline race and drive export passed", flush=True)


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
                page = browser.new_page(
                    viewport={"width": 1390, "height": 965}, has_touch=True
                )
                exercise(page, f"http://127.0.0.1:{http.server_port}/", output)
                browser.close()
            finally:
                http.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
