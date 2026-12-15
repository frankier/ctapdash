import json
import subprocess
import time
from pathlib import Path

import pytest
from selenium import webdriver


@pytest.mark.parametrize(
    "mode", ["viewer", "foreground", "background", "paced", "attached"]
)
def test_focus(mode, dashboard_url):
    with webdriver.Safari() as browser:
        browser.set_window_size(1280, 900)
        browser.get("about:blank")
        subprocess.run(["open", "-a", "Safari"], check=True)
        time.sleep(1)
        if mode == "viewer":
            browser.get(
                dashboard_url
                + "/participant/venn-time-series?source=dummy&participant=1001P_dummy_intake"
            )
        else:
            browser.execute_script(Path("src/ctapdash/static/probe.js").read_text())
            browser.execute_script(Path("tests/e2e/focus.js").read_text(), mode)
        if mode == "background":
            first = browser.current_window_handle
            browser.switch_to.new_window("tab")
            time.sleep(24)
            browser.switch_to.window(first)
        for _ in range(45):
            time.sleep(1)
            data = browser.execute_script("""
              const m=window.Bokeh?.documents?.flatMap(d=>[...d.all_models])
                .find(m=>m.type==="venn_ts.renderer.VennTimeSeriesRenderer")
              return [window.observation,window.finished,m?.error,m?.ready,document.hasFocus(),document.visibilityState]
            """)
            if (
                data[1]
                or data[2]
                or (data[0] and any(e[1] == "webglcontextlost" for e in data[0]))
            ):
                break
        print("FOCUS", mode, json.dumps(data), flush=True)
