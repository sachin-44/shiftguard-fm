"""Take the README demo screenshots from the running services (no mocked output).

Expects: FastAPI on :8000, MLflow UI on :5000 (the project's own mlruns.db) and the Streamlit
console on :8501. Writes PNGs to the folder given as the first argument. Used by
.github/workflows/screenshots.yml.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
SAMPLE = Path(sys.argv[2] if len(sys.argv) > 2 else "demo/samples/pcb1_anomaly_006.JPG")
OUT.mkdir(parents=True, exist_ok=True)


def shot(page: Page, name: str) -> None:
    page.screenshot(path=str(OUT / name), full_page=False)
    print("saved", name)


def try_step(label: str, fn) -> None:
    try:
        fn()
    except Exception as e:  # noqa: BLE001 (one failed picture must not stop the others)
        print(f"FAILED {label}: {e}")


def fastapi_docs(page: Page) -> None:
    page.goto("http://localhost:8000/docs")
    page.wait_for_selector("text=/predict", timeout=30000)
    page.wait_for_timeout(1500)
    shot(page, "api_docs.png")
    # Real call through Swagger UI: POST /predict with a VisA test image.
    op = page.locator("#operations-default-predict_predict_post")
    op.locator(".opblock-summary").click()
    op.get_by_role("button", name="Try it out").click()
    op.locator("input[type=file]").set_input_files(str(SAMPLE))
    op.get_by_role("button", name="Execute").click()
    live = op.locator(".live-responses-table .response-col_description").first
    live.wait_for(timeout=240000)
    page.wait_for_timeout(1000)
    op.locator(".live-responses-table").scroll_into_view_if_needed()
    page.mouse.wheel(0, -250)
    page.wait_for_timeout(500)
    shot(page, "api_predict.png")


def close_assistant(page: Page) -> None:
    """Close MLflow's optional chat side panel so the page itself is visible.

    The panel header holds three icon buttons (refresh, settings, close); the close button is
    the right-most button on the header's row.
    """
    try:
        header = page.get_by_text("MLflow Assistant", exact=True).first
        header.wait_for(timeout=5000)
        hb = header.bounding_box()
        best = None
        for b in page.locator("button").all():
            bb = b.bounding_box()
            if not bb or not b.is_visible():
                continue
            same_row = abs((bb["y"] + bb["height"] / 2) - (hb["y"] + hb["height"] / 2)) < 20
            if same_row and bb["x"] > hb["x"] and (best is None or bb["x"] > best[0]):
                best = (bb["x"], b)
        if best is None:
            raise RuntimeError("no close button on the header row")
        best[1].click()
        page.wait_for_timeout(1000)
        if header.is_visible():
            raise RuntimeError("panel still visible after clicking close")
        print("assistant panel closed")
    except Exception as e:  # noqa: BLE001
        print("assistant panel not closed:", e)


def mlflow_pages(page: Page) -> None:
    page.goto("http://localhost:5000/")
    page.wait_for_timeout(4000)
    try:
        page.get_by_text("Model training", exact=True).first.click()
        page.wait_for_timeout(2000)
    except Exception as e:  # noqa: BLE001
        print("mode switch failed:", e)
    close_assistant(page)
    page.goto("http://localhost:5000/#/models/shiftguard-head")
    page.wait_for_selector("text=shiftguard-head", timeout=60000)
    page.wait_for_timeout(4000)
    close_assistant(page)
    shot(page, "mlflow_registry.png")
    page.goto("http://localhost:5000/#/experiments/1/runs")
    page.wait_for_timeout(8000)
    close_assistant(page)
    shot(page, "mlflow_runs.png")


def streamlit_pages(page: Page) -> None:
    page.goto("http://localhost:8501/")
    page.wait_for_selector("text=ShiftGuard-FM: industrial inspection console", timeout=120000)
    page.wait_for_timeout(3000)
    page.locator("input[type=file]").first.set_input_files(str(SAMPLE))
    page.wait_for_selector("text=Decision:", timeout=240000)
    page.wait_for_timeout(2000)
    shot(page, "console_inspect.png")

    page.get_by_role("tab", name="Scenario replay").click()
    page.wait_for_timeout(3000)
    # Pick the held-out heavy-blur scenario in the second select box.
    page.locator("[data-testid=stSelectbox]").nth(1).click()
    page.get_by_role("option", name="heavy_blur").click()
    page.wait_for_timeout(5000)
    shot(page, "console_replay.png")

    page.get_by_role("tab", name="Model registry").click()
    page.wait_for_timeout(3000)
    shot(page, "console_registry.png")

    page.get_by_role("tab", name="Monitoring").click()
    page.wait_for_timeout(8000)
    shot(page, "console_monitoring.png")


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    try_step("fastapi", lambda: fastapi_docs(page))
    try_step("mlflow", lambda: mlflow_pages(page))
    try_step("streamlit", lambda: streamlit_pages(page))
    browser.close()
