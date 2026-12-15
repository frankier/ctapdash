"""Temporary control experiments on a single macOS host."""

from pathlib import Path

from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait

PROBE = Path(__file__).with_name("probe.js").read_text()


def test_graphics(dashboard_url):
    with webdriver.Safari() as safari:
        safari.get(dashboard_url + "/setup")
        print("Safari baseline", safari.execute_script(PROBE))
        safari.get(
            dashboard_url
            + "/participant/venn-time-series?source=dummy&participant=1001P_dummy_intake"
        )
        WebDriverWait(safari, 120).until(
            lambda driver: driver.execute_script("""
            const m = window.Bokeh?.documents?.flatMap(d => [...d.all_models])
              .find(m => m.type === "venn_ts.renderer.VennTimeSeriesRenderer")
            if (!m || !(m.ready || m.error)) return false
            window.probeView = Bokeh.index.find_one(m)
            return !!window.probeView
            """)
        )
        print("Safari viewer", safari.execute_script(PROBE))
    with webdriver.Chrome() as chrome:
        chrome.get(dashboard_url + "/setup")
        print("Chrome baseline", chrome.execute_script(PROBE))
