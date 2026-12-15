"""Isolate the viewer shader from Bokeh, the dataset and tile handling."""

from pathlib import Path

from selenium import webdriver


def test_shader():
    source = Path("src/venn_ts/vennrender.ts").read_text()
    shaders = [
        source.split(f"const {stage}_source = `")[1].split("`")[0]
        for stage in ("vertex", "fragment")
    ]
    with webdriver.Safari() as safari:
        safari.set_script_timeout(180)
        safari.get("about:blank")
        for bound in [16, 2048]:
            print(
                "Isolated shader",
                bound,
                safari.execute_script(
                    Path(__file__).with_name("probe.js").read_text(), *shaders, bound
                ),
                flush=True,
            )
