"""Launch the real dashboard with a test-controlled range-pyramid worker."""

import os
import time
from pathlib import Path

from ctapdash.io import cache
from ctapdash.io.cache import _cache_builder_loop


def gated_worker(conn):
    build = cache.build_job
    release = Path(os.environ["CTAP_TEST_OVERVIEW_GATE"])

    def gated_build(job):
        if job.key[0] == "rangepyramid":
            deadline = time.monotonic() + 60
            while not release.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not release.exists():
                raise TimeoutError("Test did not release range pyramid")
            if release.read_text() == "fail":
                raise ValueError("Range pyramid failure requested by test")
        build(job)

    cache.build_job = gated_build
    _cache_builder_loop(conn)


if __name__ == "__main__":
    from ctapdash.cli import main

    cache._cache_builder_loop = gated_worker
    raise SystemExit(main())
