"""Run the actual CLI in an isolated process with temporary data and caches."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from tests.dummy_data import write_dataset, write_eeglab


@pytest.fixture(scope="session")
def dashboard_url(tmp_path_factory, request):
    directory = tmp_path_factory.mktemp("dashboard")
    config = write_dataset(directory)
    if getattr(request, "param", None) == "zoom":
        import numpy as np

        rng = np.random.default_rng(42)
        signal = rng.standard_normal((1, 16, 60_000), dtype=np.float32)
        for step in ("1_load", "2_rough_clean", "3_fine_clean"):
            write_eeglab(
                directory / "TAPPED" / step,
                stem="1001P_dummy_intake",
                samples=signal
                + 0.1 * rng.standard_normal(signal.shape, dtype=np.float32),
            )
    if getattr(request, "param", None) in ("branches", "single"):
        from tests.dummy_data import write_branches

        write_branches(directory / "TAPPED", single=request.param == "single")
    if getattr(request, "param", None) == "damaged":
        root = directory / "TAPPED"
        for step in ("1_load", "2_rough_clean"):
            write_eeglab(root / step, stem="mixed", n_times=512)
        mixed = root / "1_load" / "mixed.fdt"
        with mixed.open("r+b") as samples:
            samples.truncate(mixed.stat().st_size - 8)
        broken = write_eeglab(root / "1_load", stem="broken")
        broken.write_bytes(broken.read_bytes()[:128])
        (root / "1_load" / "invalid.set").write_bytes(b"not MATLAB")
        (root / "1_load" / "._mixed.set").write_bytes(b"AppleDouble sidecar")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, MPLCONFIGDIR=str(directory / "matplotlib"))
    env["_MNE_FAKE_HOME_DIR"] = str(directory)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    gated = getattr(request, "param", None) in ("cold_overview", "failed_overview")
    launcher = ["-m", "ctapdash"]
    if gated:
        env["CTAP_TEST_OVERVIEW_GATE"] = str(directory / "release")
        launcher = ["-m", "tests.e2e.gated_dashboard"]
    with (directory / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                *launcher,
                "--config",
                str(config),
                "--mode",
                "server",
                "--port",
                str(port),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with urlopen(url + "/setup", timeout=1) as response:
                        if response.status == 200:
                            break
                except URLError, TimeoutError:
                    time.sleep(0.1)
            else:
                log.seek(0)
                pytest.fail("Dashboard failed to start:\n" + log.read())
            yield ((url, directory / "release") if gated else url)
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture(scope="session")
def managed_dashboard(tmp_path_factory):
    """A fresh browser-mode launch with an isolated platform config directory."""
    directory = tmp_path_factory.mktemp("managed-dashboard")
    write_dataset(directory)
    source = directory / "TAPPED"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.pop("CTAPDASH_SETTINGS", None)
    env.update(
        XDG_CONFIG_HOME=str(directory / "config-home"),
        APPDATA=str(directory / "config-home"),
        HOME=str(directory),
        MPLCONFIGDIR=str(directory / "matplotlib"),
        _MNE_FAKE_HOME_DIR=str(directory),
        PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"),
    )
    with (directory / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "ctapdash", "--mode", "server", "--port", str(port)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with urlopen(url + "/setup", timeout=1) as response:
                        if response.status == 200:
                            break
                except URLError, TimeoutError:
                    time.sleep(0.1)
            else:
                log.seek(0)
                pytest.fail("Managed dashboard failed to start:\n" + log.read())
            yield url, source, directory
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture(scope="module")
def e2e_browser(browser_name, pytestconfig):
    # The plugin's session-scoped sync Playwright loop stays active during the
    # unit tests, preventing their asyncio.run() calls. Close it after this module.
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = getattr(playwright, browser_name).launch(
            headless=not pytestconfig.getoption("--headed")
        )
        yield browser
        browser.close()


@pytest.fixture
def page(e2e_browser):
    context = e2e_browser.new_context()
    page = context.new_page()
    yield page
    context.close()
