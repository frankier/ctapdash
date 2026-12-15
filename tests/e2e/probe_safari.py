import time
from selenium import webdriver


def test_shader(dashboard_url):
    for mode in ["noblit", "cpu", "preserve", "depth", "full"]:
        with webdriver.Safari() as safari:
            safari.set_window_size(1280, 900)
            safari.get(
                dashboard_url
                + "/participant/venn-time-series?source=dummy&participant=1001P_dummy_intake#"
                + mode
            )
            for _ in range(20):
                time.sleep(1)
                result = safari.execute_script("""
                const m = window.Bokeh?.documents?.flatMap(d => [...d.all_models])
                  .find(m => m.type === "venn_ts.renderer.VennTimeSeriesRenderer")
                return {trace:window.trace, draws, lost, error:m?.error, ready:m?.ready}
                """)
                if result.get("error") or result.get("lost") or result["draws"] > 0:
                    break
            print("Experiment", mode, result, flush=True)
