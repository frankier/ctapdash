"""Opt-in Selenium benchmark. Run this file explicitly with pytest."""

import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import pytest
from selenium import webdriver


def browser(name):
    if name == "safari":
        return webdriver.Safari()
    if name == "firefox":
        options = webdriver.FirefoxOptions()
        options.set_preference("webgl.force-enabled", True)
        return webdriver.Firefox(options=options)
    driver = {"chrome": webdriver.Chrome, "edge": webdriver.Edge}[name]
    options = webdriver.ChromeOptions() if name == "chrome" else webdriver.EdgeOptions()
    options.add_argument("--headless")
    options.add_argument("--enable-unsafe-swiftshader")
    return driver(options=options)


def summarize(steps, period):
    frames = np.array([s["frame_ms"] for s in steps], dtype=float)
    painted = [[p for p in s["paints"] if p["matches"]] for s in steps]
    delays = [ps[0]["delay"] for ps in painted if ps]
    updates = [s["time"] + ps[0]["delay"] for s, ps in zip(steps, painted) if ps]
    complete = sum(any(p["complete"] for p in ps) for ps in painted)
    return {
        "Painted %": 100 * len(delays) / len(steps),
        "Complete %": 100 * complete / len(steps),
        "Lag p95 (ms)": np.percentile(delays, 95),
        "Longest update gap (ms)": max(np.diff([float(steps[0]["time"]), *updates])),
        "Frame p95 (ms)": np.percentile(frames, 95),
        "Worst (ms)": max(frames),
        "Jitter p95 (ms)": np.percentile(abs(np.diff(frames)), 95),
        "Est. dropped": int(np.maximum(0, np.floor(frames / period + 0.5) - 1).sum()),
        "Final complete (ms)": next(p["delay"] for p in painted[-1] if p["complete"]),
    }


@pytest.mark.parametrize("dashboard_url", ["zoom"], indirect=True)
@pytest.mark.parametrize(
    "trial", ["mixed1", "visible1", "visible2", "mixed2", "mixed3", "visible3"]
)
def test_zoom(dashboard_url, trial):
    name = os.environ.get("ZOOM_BROWSER", "chrome")
    with browser(name) as driver:
        driver.set_window_size(1280, 900)
        driver.set_script_timeout(300)
        driver.get(
            dashboard_url
            + "/participant/venn-time-series?source=dummy&participant=1001P_dummy_intake"
        )
        script = Path(__file__).with_name("zoom.js").read_text()
        probe = """
  const initialSeq = model.request_seq
  const pages = view.request_pages.bind(view)
  let tiles = 0, speculative = 0
  view.request_pages = (prefetch) => {
    if (MIXED && !prefetch) return false
    const seq = model.request_seq
    const missing = pages(prefetch)
    if (seq !== model.request_seq) {
      tiles += model.requested_tiles.length
      for (const [layer, factor, x, y] of model.requested_tiles)
        if (!view.visible_x_pages(layer, factor).includes(x) ||
            !view.visible_channel_pages().includes(y)) speculative++
    }
    return missing
  }
  const idle = []
""".replace("MIXED", "true" if trial.startswith("mixed") else "false")
        script = script.replace("const idle = []", probe).replace(
            "return {idle, scenarios",
            "return {tiles, speculative, requests: model.request_seq - initialSeq, idle, scenarios",
        )
        result = driver.execute_async_script(script)
        assert result["tiles"] > 0
        assert "error" not in result, result.get("error")
        result["browser"] = name
        result["version"] = driver.capabilities["browserVersion"]
    period = median(result["idle"])
    summary = result["summary"] = {
        label: summarize(steps, period) for label, steps in result["scenarios"].items()
    }
    output = Path("profiles") / f"zoom-{name}-{trial}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    columns = next(iter(summary.values())).keys()
    report = [
        f"### VennDiff zoom on {name} {result['version']} (idle {period:.2f} ms)",
        "",
        " | ".join(["Scenario", *columns]),
        " | ".join(["---"] * (len(columns) + 1)),
    ]
    for label, row in summary.items():
        report.append(" | ".join([label, *(f"{v:.2f}" for v in row.values())]))
    print("\n".join(report))
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as file:
            print("\n".join(report), file=file)
