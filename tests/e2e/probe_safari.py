"""Isolate repeated canvas copies and sample the local runner GPU process on stalls."""

import os
import pytest
from concurrent.futures import ThreadPoolExecutor
import subprocess
import threading
import time
from pathlib import Path

from selenium import webdriver

SCRIPT = Path("tests/e2e/focus.js").read_text()


def gpu():
    return subprocess.getoutput("pgrep -f '^.*/com.apple.WebKit.GPU$'").split()


def sample_one(pid):
    out = Path(f"web-{pid}.txt")
    subprocess.run(["sample", pid, "1", "10", "-file", str(out)], timeout=9)
    if out.exists():
        main = out.read_text(errors="replace").split("Call graph:")[-1].split("Thread_")
        if len(main) > 1:
            print("STACK", pid, main[1][:6500], flush=True)


def sample():
    pids = subprocess.getoutput("pgrep -f '^.*/com.apple.WebKit.WebContent$'").split()
    print("PROBE content", pids, flush=True)
    with ThreadPoolExecutor() as pool:
        list(pool.map(sample_one, pids))


@pytest.mark.parametrize("mode", os.environ["MODES"].split(","))
def test_copies(mode):
    with webdriver.Safari() as browser:
        browser.get("about:blank")
        timer = threading.Timer(3, sample)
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
            browser.execute_script("return [window.lost, window.gl?.isContextLost()]"),
            gpu(),
            flush=True,
        )
