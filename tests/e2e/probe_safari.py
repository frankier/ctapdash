import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from selenium import webdriver


@pytest.mark.parametrize("dashboard_url", ["zoom"], indirect=True)
@pytest.mark.parametrize("mode", os.environ["MODES"].split(","))
def test_focus(mode, dashboard_url):
    with webdriver.Safari() as browser:
        browser.set_window_size(1280, 900)
        browser.set_script_timeout(300)
        if mode != "default":
            browser.get("about:blank")
            if mode != "wait":
                subprocess.run(["open", "-a", "Safari"], check=True)
            if mode == "finder":
                subprocess.run(["open", "-a", "Finder"], check=True)
            time.sleep(1)
        browser.get(
            dashboard_url
            + "/participant/venn-time-series?source=dummy&participant=1001P_dummy_intake"
        )
        result = browser.execute_async_script(Path("tests/e2e/zoom.js").read_text())
        data = browser.execute_script("""
            return [window.observation,document.hasFocus(),document.visibilityState]
        """)
        print(
            "FOCUS",
            mode,
            json.dumps(data),
            result.get("error", "benchmark passed"),
            flush=True,
        )
