"""Isolate repeated canvas copies and sample the local runner GPU process on stalls."""

import os
import subprocess
import threading
import time
from pathlib import Path

from selenium import webdriver

SCRIPT = Path("tests/e2e/focus.js").read_text()


def gpu():
    return subprocess.getoutput("pgrep -f '^.*/com.apple.WebKit.GPU$'").split()


def sample(mode):
    for pid in gpu():
        out = Path(f"gpu-{mode}-{pid}.txt")
        subprocess.run(["sample", pid, "1", "10", "-file", str(out)], timeout=8)
        if out.exists():
            print("STACK", out, flush=True)
            print(
                out.read_text(errors="replace").split("Binary Images:")[0][:40000],
                flush=True,
            )


def test_copies():
    for mode in os.environ["MODES"].split(","):
        with webdriver.Safari() as browser:
            browser.get("about:blank")
            if mode != "cold":
                print(
                    "PROBE warmup",
                    mode,
                    browser.execute_script(SCRIPT, "warm", 4),
                    gpu(),
                    flush=True,
                )
                time.sleep(6)
                print(
                    "PROBE check",
                    mode,
                    browser.execute_script(SCRIPT, "warm", 1),
                    gpu(),
                    flush=True,
                )
            timer = threading.Timer(3, sample, args=[mode])
            timer.start()
            try:
                trace = browser.execute_script(SCRIPT, mode, 5)
            finally:
                timer.cancel()
                timer.join()
            time.sleep(1)
            print(
                "PROBE result",
                mode,
                trace,
                browser.execute_script("return [lost, gl.isContextLost()]"),
                gpu(),
                flush=True,
            )
