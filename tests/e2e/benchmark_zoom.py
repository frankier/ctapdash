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
    "trial", ["normal1", "skip1", "skip2", "normal2", "nofallback1", "nofallback2"]
)
def test_zoom(dashboard_url, trial):
    variant = os.environ["VARIANT"]
    if variant == "main" and trial.startswith("nofallback"):
        pytest.skip()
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
  const gl = view.get_resources().gl
  const debug = gl.getExtension("WEBGL_debug_renderer_info")
  const gpu = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : "unknown"
  const original = gl.drawArrays.bind(gl)
  let calls = 0, vertices = 0
  gl.drawArrays = (mode, first, count) => {
    calls++
    vertices += count
    if (NORMAL) original(mode, first, count)
  }
  const initialSeq = model.request_seq
  const idle = []
""".replace("NORMAL", "false" if trial.startswith("skip") else "true")
        if trial.startswith("nofallback"):
            probe += """
  const visible = view.visible_ranges
  view.visible_ranges = function* () {
    for (const item of visible.call(this))
      if (item[1].factor === this.selected_range_factor) yield item
  }
"""
        script = script.replace("const idle = []", probe).replace(
            "return {idle, scenarios",
            "return {calls, vertices, gpu, requests: model.request_seq - initialSeq, idle, scenarios",
        )
        result = driver.execute_async_script(script)
        assert result["calls"] > 0
        assert "error" not in result, result.get("error")
        result["browser"] = name
        result["version"] = driver.capabilities["browserVersion"]
    period = median(result["idle"])
    summary = result["summary"] = {
        label: summarize(steps, period) for label, steps in result["scenarios"].items()
    }
    output = Path("profiles") / f"zoom-{name}-{variant}-{trial}.json"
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
