"""Read the display subset of ctapinputs v1 without requiring an Octave installation."""

from functools import lru_cache
from pathlib import Path

from ctapinputs.manifest import Job


@lru_cache(maxsize=8)
def _load(path, mtime_ns, size):
    return Job.model_validate_json(path.read_bytes()).plan


def planned_steps(root):
    root = Path(root).resolve()
    tapped = next((p for p in (root, *root.parents) if p.name == "TAPPED"), root)
    path = tapped / "ctap-job.json"
    try:
        stat = path.stat()
        plan = _load(path, stat.st_mtime_ns, stat.st_size)
    except OSError, ValueError:
        return [], []
    relative = root.relative_to(tapped).as_posix()
    matches = [run for run in plan.instances if run.analysisRoot == relative]
    if len(matches) != 1:
        return [], []
    return matches[0].stepSets, plan.cases
