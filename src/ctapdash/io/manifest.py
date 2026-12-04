"""Read the display subset of ctapinputs v1 without requiring an Octave installation."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError


class Call(BaseModel):
    operation: str
    funAtSet: int
    args: dict


class StepSet(BaseModel):
    id: str
    qcSet: int
    save: bool
    calls: list[Call]


class Instance(BaseModel):
    analysisRoot: str
    stepSets: list[StepSet]


class Plan(BaseModel):
    instances: list[Instance]
    cases: list[str]


class Job(BaseModel):
    format: Literal["ctap-job"]
    schemaVersion: Literal[1]
    plan: Plan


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
    except OSError, ValidationError, ValueError:
        return [], []
    relative = root.relative_to(tapped).as_posix()
    matches = [run for run in plan.instances if run.analysisRoot == relative]
    if len(matches) != 1:
        return [], []
    return matches[0].stepSets, plan.cases
