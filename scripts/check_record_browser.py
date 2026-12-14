"""Installed simulator and keyboard download journey in hosted Chrome."""
import socket
from threading import Thread
from time import monotonic, sleep

import uvicorn
from playwright.sync_api import expect, sync_playwright

from qubitguard.records import read_shot
from qubitguard.server import app


def inspect(browser, url, width):
    page = browser.new_page(viewport={"width": width, "height": 850},
                            locale="en-US", reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    save = page.locator("#save-shot")
    expect(save).to_be_enabled(timeout=30000)
    expect(page.locator("#pair-wins")).to_have_text("82")
    expect(page.locator("#pair-losses")).to_have_text("83")
    page.locator("#pair-noise").select_option("0.012")
    expect(page.locator("#pair-summary")).to_contain_text("20,000 shared test shots")
    page.locator("#seed").fill("99")
    expect(page.locator("#save-note")).to_contain_text("Settings changed")
    save.focus()
    with page.expect_download() as action:
        page.keyboard.press("Enter")
    _, result = read_shot(action.value.path())
    assert result["settings"]["seed"] == 75 and result["reported_checkpoint_sha256"]
    expect(save).to_be_focused()
    original = action.value.path().read_bytes()
    graph = page.locator("#lattice").inner_html()
    status = page.locator("#replay-status").text_content()

    def incomplete(route):
        response = route.fetch()
        shot = response.json()
        del shot["qubits"]
        route.fulfill(response=response, json=shot)

    page.route("**/api/simulate", incomplete, times=1)
    page.locator("#simulate").press("Enter")
    expect(page.locator("#shot-error")).to_contain_text("qubits")
    expect(page.locator("#replay-status")).to_have_text(status)
    assert page.locator("#lattice").inner_html() == graph
    with page.expect_download() as retry:
        save.press("Enter")
    assert retry.value.path().read_bytes() == original
    page.locator("#basis").select_option("z")
    page.locator("#simulate").press("Enter")
    expect(page.locator("#replay-status")).to_contain_text("Seed 99")
    expect(page.locator('[data-result="neural"]')).to_contain_text("Unavailable")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    page.close()
    print(f"Verified keyboard shot download and Z memory at {width}px")


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                if not worker.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Laboratory did not start on loopback")
                sleep(.05)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome")
                try:
                    for width in (390, 1280):
                        inspect(browser, f"http://127.0.0.1:{port}", width)
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
