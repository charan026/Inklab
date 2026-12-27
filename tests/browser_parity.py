"""Compare the browser ensemble with the Python service on the same inputs."""

import os
import shutil

from playwright.sync_api import sync_playwright


def check(page):
    page.goto(os.getenv("SITE_URL", "http://127.0.0.1:4173/"))
    server = os.getenv("INKLAB_URL", "http://127.0.0.1:8000/").rstrip("/")
    report = page.request.get(server + "/api/report").json()
    ids = [report["samples"][str(i)][0] for i in range(10)] + report["samples"]["missed"]
    worst = 0.0
    for sample in ids:
        pixels = page.request.get(f"{server}/api/samples/{sample}").json()["pixels"]
        run = page.request.post(server + "/api/analyze", data={"pixels": pixels}).json()
        web = page.evaluate(
            """async pixels => {
              const { browserApi } = await import('./browser.js')
              return browserApi('analyze',{pixels})
            }""",
            pixels,
        )
        assert run["review"] == web["review"]
        assert run["ensemble"]["digit"] == web["ensemble"]["digit"]
        assert [r["label"] for r in web["neighbors"]] == [r["label"] for r in run["neighbors"]]
        for k in run["models"]:
            a = run["models"][k]["probabilities"]
            b = web["models"][k]["probabilities"]
            worst = max(worst, max(abs(x - y) for x, y in zip(a, b, strict=True)))
        assert [r["digit"] for r in run["stress"]] == [r["digit"] for r in web["stress"]]
    assert worst < 1e-4, worst
    print(f"{len(ids)} examples passed, max probability difference {worst:.2e}")


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=shutil.which("chromium"))
        check(browser.new_page())
        browser.close()
