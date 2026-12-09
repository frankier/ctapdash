"""Match CTAP instances to output directories and their parent checkpoints."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from ctapinputs.manifest import display_plan


class Study:
    def __init__(self, path, plan):
        self.root = path.parent
        self.cases = plan.cases
        self.instances = {}
        self.children = defaultdict(list)
        self.by_path = {}
        for run in plan.instances:
            key = run.id or run.analysisRoot
            directory = self.directory(run)
            if key in self.instances or directory in self.by_path:
                raise ValueError(f"Duplicate instance or analysis directory: {key}")
            self.instances[key] = run
            self.by_path[directory] = run
            parent = run.source.instanceId if run.source.kind == "checkpoint" else None
            self.children[parent].append(key)
        for key in self.instances:
            self.ancestors(key)

    def directory(self, run):
        relative = Path(run.analysisRoot)
        directory = (self.root / relative).resolve()
        if relative.is_absolute() or not directory.is_relative_to(self.root):
            raise ValueError(f"Invalid analysis directory: {relative}")
        return directory

    def checkpoints(self, key):
        groups = defaultdict(list)
        for child in self.children[key]:
            groups[self.instances[child].source.stepSetId].append(child)
        return groups

    def ancestors(self, key):
        chain = []
        while self.instances[key].source.kind == "checkpoint":
            key = self.instances[key].source.instanceId
            if key not in self.instances or key in chain:
                raise ValueError("Invalid parent checkpoint in CTAP manifest")
            chain.append(key)
        return list(reversed(chain))


@lru_cache(maxsize=8)
def _load(path, mtime_ns, size):
    return Study(path, display_plan(path.read_bytes()))


def read_study(root):
    path = Path(root).resolve() / "ctap-job.json"
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _load(path, stat.st_mtime_ns, stat.st_size)


def analysis_directories(sources):
    directories = set()
    for source in sources:
        root = Path(source).resolve()
        try:
            study = read_study(root)
            if study is None:
                directories.add(root)
            else:
                directories.update(
                    study.directory(run) for run in study.instances.values()
                )
        except OSError, ValueError:
            continue  # The study overview displays the manifest diagnostic.
    return sorted(path for path in directories if path.is_dir())


def planned_steps(root):
    root = Path(root).resolve()
    for parent in (root, *root.parents):
        try:
            study = read_study(parent)
        except OSError, ValueError:
            break
        if study:
            run = study.by_path.get(root)
            if run:
                return run.stepSets, study.cases
            break
    return [], []
