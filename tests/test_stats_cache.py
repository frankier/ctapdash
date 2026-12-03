import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import xarray as xr
from bokeh.document import Document

from ctapdash.io.cache import REGISTERED, CacheJobError, job_key
from ctapdash.io.paths import DatasetPaths, ObservationData
from ctapdash.io.stats_cache import DATASET_STATS, DatasetStatsCache
from ctapdash.io.xarray import save_xarray
from venn_ts.plot import _stats_extrema, venn_time_series_bokeh


def stats_fixture():
    return xr.Dataset(
        {
            "min": (("recording", "channel"), [[-2.0, -1.0], [0.0, 1.0]]),
            "max": (("recording", "channel"), [[2.0, 1.0], [3.0, 4.0]]),
        },
        coords={
            "channel": ["Cz", "Pz"],
            "participant": ("recording", ["p", "p"]),
            "step": ("recording", [1, 2]),
        },
    )


def test_shared_mapping_and_retry(tmp_path, monkeypatch):
    path = DatasetPaths(tmp_path).stats
    path.parent.mkdir()
    save_xarray(stats_fixture(), path)
    cache = DatasetStatsCache()
    hurrier = SimpleNamespace(
        hurry=AsyncMock(side_effect=[RuntimeError("worker failed"), None])
    )
    monkeypatch.setitem(REGISTERED, str(tmp_path), hurrier)

    async def run():
        with pytest.raises(RuntimeError, match="worker failed"):
            await cache.get(tmp_path)
        a, b = await asyncio.gather(cache.get(tmp_path), cache.get(tmp_path / "."))
        assert a is b is cache.get_cached(tmp_path)
        assert not a["min"].data.flags.writeable
        backing = a["min"].data
        while not isinstance(backing, np.memmap) and backing.base is not None:
            backing = backing.base
        assert isinstance(backing, np.memmap)
        assert hurrier.hurry.await_count == 2
        cache.invalidate(tmp_path)
        assert cache.get_cached(tmp_path) is None
        # Invalidating ownership must not close a consumer's mapping.
        np.testing.assert_array_equal(a["min"], [[-2, -1], [0, 1]])

    asyncio.run(run())


def test_invalidation_during_load(tmp_path, monkeypatch):
    cache = DatasetStatsCache()
    import ctapdash.io.stats_cache as module

    loaded = []

    def load(*args, **kwargs):
        result = stats_fixture()
        loaded.append(result)
        return result

    monkeypatch.setattr(module, "load_xarray", load)

    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        async def hurry(*args):
            started.set()
            await release.wait()

        monkeypatch.setitem(REGISTERED, str(tmp_path), SimpleNamespace(hurry=hurry))
        old = asyncio.create_task(cache.get(tmp_path))
        await started.wait()
        cache.invalidate(tmp_path)
        new = asyncio.create_task(cache.get(tmp_path))
        release.set()
        a, b = await asyncio.gather(old, new)
        assert a is b is cache.get_cached(tmp_path)
        assert len(loaded) == 1

    asyncio.run(run())


def test_unregistered_and_load_failure_retry(tmp_path, monkeypatch):
    cache = DatasetStatsCache()

    async def run():
        with pytest.raises(RuntimeError, match="not registered"):
            await cache.get(tmp_path)
        monkeypatch.setitem(
            REGISTERED, str(tmp_path), SimpleNamespace(hurry=AsyncMock())
        )
        with pytest.raises(FileNotFoundError):
            await cache.get(tmp_path)
        path = DatasetPaths(tmp_path).stats
        path.parent.mkdir()
        save_xarray(stats_fixture(), path)
        assert await cache.get(tmp_path) is cache.get_cached(tmp_path)

    asyncio.run(run())


def test_stats_selection_and_invalid_bounds():
    stats = stats_fixture()
    np.testing.assert_array_equal(
        _stats_extrema(stats, "p", "1", ["Pz", "Cz"]), [[-1, 1], [-2, 2]]
    )
    with pytest.raises(ValueError, match="found 0"):
        _stats_extrema(stats, "missing", 1, ["Cz"])
    with pytest.raises(ValueError, match="found 2"):
        _stats_extrema(xr.concat([stats, stats], dim="recording"), "p", 1, ["Cz"])
    with pytest.raises(KeyError):
        _stats_extrema(stats, "p", 1, ["missing"])
    for value in [np.nan, np.inf, 3.0]:
        modified = stats.copy(deep=True)
        modified["min"].data[0, 0] = value
        with pytest.raises(ValueError, match="Invalid min/max"):
            _stats_extrema(modified, "p", 1, ["Cz"])
    stats["min"].data[0, 0] = 2.0
    np.testing.assert_array_equal(_stats_extrema(stats, "p", 1, ["Cz"]), [[2.0, 2.0]])


@pytest.fixture
def comparison_frame(monkeypatch):
    from bokeh.models import Div
    import venn_ts.plot as plot
    import ctapdash.channels as channels

    loaded = []

    def frame(doc, dataset, steps):
        loading = Div(text="Preparing EEG overview...")
        doc.add_root(loading)
        return loading, lambda stats, metadata: loaded.extend(
            dataset.get_step_sets(usable=True)
        )

    monkeypatch.setattr(plot, "_build_comparison", frame)
    monkeypatch.setattr(channels, "participant_channel_metadata", lambda dataset: {})
    return loaded


def finish_preparation(doc):
    # Bokeh runs the cache waiter without the lock, then publishes under the lock.
    (waiter,) = doc.session_callbacks
    assert waiter.callback.nolock
    asyncio.run(waiter.callback())
    for callback in list(doc.session_callbacks):
        callback.callback()


@pytest.mark.parametrize(
    "destroy,error", [(False, False), (True, False), (False, True)]
)
def test_direct_bokeh_miss(tmp_path, monkeypatch, destroy, error, comparison_frame):

    dataset = SimpleNamespace(
        source_path=tmp_path, get_step_sets=lambda **kwargs: [(1, tmp_path)]
    )
    monkeypatch.setattr(ObservationData, "from_bokeh_doc", lambda doc: dataset)
    monkeypatch.setattr(DATASET_STATS, "get_cached", lambda root: None)
    doc = Document()

    async def get(root):
        if destroy:
            for callback in doc.session_destroyed_callbacks:
                callback(None)
            await asyncio.wait_for(asyncio.Event().wait(), timeout=2)
        if error:
            raise RuntimeError("stats worker failed")
        return stats_fixture()

    monkeypatch.setattr(DATASET_STATS, "get", get)
    venn_time_series_bokeh(doc)
    if destroy:
        with pytest.raises(asyncio.CancelledError):
            finish_preparation(doc)
    else:
        finish_preparation(doc)
    assert bool(comparison_frame) == (not destroy and not error)
    if error:
        assert "stats worker failed" in doc.roots[0].text
    if destroy:
        assert doc.roots[0].text == "Preparing EEG overview..."


@pytest.mark.parametrize("healthy", [False, True])
def test_direct_bokeh_checks_participant_before_stats(
    tmp_path, monkeypatch, healthy, comparison_frame
):
    from tests.dummy_data import write_eeglab

    bad = write_eeglab(tmp_path / "1_load", stem="p")
    good = write_eeglab(tmp_path / "2_clean", stem="p") if healthy else None
    write_eeglab(tmp_path / "1_load", stem="other")
    dataset = ObservationData(tmp_path, "p")
    problems = {}
    calls = []

    async def hurry(kind, file):
        assert kind == "transpose"
        calls.append(file[1])
        if file[1] == bad:
            problem = CacheJobError(job_key(kind, file), "bad samples")
            problems[file] = problem
            raise problem

    warmer = SimpleNamespace(hurry=hurry, problem=problems.get, ready=lambda *_: True)
    monkeypatch.setitem(REGISTERED, str(tmp_path), warmer)
    monkeypatch.setattr(ObservationData, "from_bokeh_doc", lambda doc: dataset)
    monkeypatch.setattr(DATASET_STATS, "get_cached", lambda root: None)
    doc = Document()

    async def get(root):
        assert calls == [bad, good]
        assert doc.roots[0].text == "Preparing EEG overview..."
        return stats_fixture()

    get_stats = AsyncMock(side_effect=get)
    monkeypatch.setattr(DATASET_STATS, "get", get_stats)
    venn_time_series_bokeh(doc)
    assert doc.roots[0].text == "Preparing EEG overview..."
    finish_preparation(doc)
    if healthy:
        get_stats.assert_awaited_once_with(tmp_path)
        assert comparison_frame == [(2, good.parent)]
    else:
        get_stats.assert_not_awaited()
        assert calls == [bad]
        assert (
            doc.roots[0].text
            == "No usable step sets are available for this participant."
        )


@pytest.mark.parametrize("fail_first", [False, True])
def test_cached_stats_wait_for_selected_overviews(
    tmp_path, monkeypatch, fail_first, comparison_frame
):

    from tests.dummy_data import write_eeglab

    paths = [write_eeglab(tmp_path / f"{step}_step", stem="p") for step in range(1, 5)]
    dataset = ObservationData(tmp_path, "p")
    doc = Document()
    ready = set()
    problems = {}
    requested = []

    async def hurry(kind, file):
        assert kind == "rangepyramid"
        assert not comparison_frame
        assert doc.roots[0].text == "Preparing EEG overview..."
        requested.append(file[1])
        if fail_first and file[1] == paths[0]:
            problems[file] = CacheJobError(job_key(kind, file), "bad overview")
            raise problems[file]
        ready.add(file)

    warmer = SimpleNamespace(
        hurry=hurry, problem=problems.get, ready=lambda kind, file: file in ready
    )
    monkeypatch.setitem(REGISTERED, str(tmp_path), warmer)
    monkeypatch.setattr(ObservationData, "from_bokeh_doc", lambda doc: dataset)
    monkeypatch.setattr(DATASET_STATS, "get_cached", lambda root: stats_fixture())
    venn_time_series_bokeh(doc)
    assert not comparison_frame
    finish_preparation(doc)
    assert requested == paths[: 3 if fail_first else 2]
    assert comparison_frame == dataset.get_step_sets(usable=True)

    # A second session reuses the same ready overviews.
    warm_doc = Document()
    venn_time_series_bokeh(warm_doc)
    finish_preparation(warm_doc)
    assert requested == paths[: 3 if fail_first else 2]
    assert comparison_frame == dataset.get_step_sets(usable=True) * 2


def test_registration_and_shutdown_invalidate(tmp_path, monkeypatch):
    from multiprocessing import Pipe
    from ctapdash.io.cache import CacheHurrier

    parent, worker = Pipe()
    process = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: False)
    hurrier = CacheHurrier(SimpleNamespace(process=process), parent)
    monkeypatch.setattr(DATASET_STATS, "_entries", {tmp_path: stats_fixture()})
    monkeypatch.setattr(DATASET_STATS, "_locks", {})
    try:
        hurrier.add_dataset(tmp_path)
        assert DATASET_STATS.get_cached(tmp_path) is None
        assert worker.recv() == ("add_dataset", str(tmp_path))
        # A redundant registration during scanning doesn't discard a live entry.
        stats = stats_fixture()
        DATASET_STATS._entries[tmp_path] = stats
        hurrier.add_dataset(tmp_path)
        assert DATASET_STATS.get_cached(tmp_path) is stats
        hurrier.scanning.clear()
        hurrier.add_dataset(tmp_path)
        assert DATASET_STATS.get_cached(tmp_path) is None
        assert worker.recv() == ("add_dataset", str(tmp_path))
        DATASET_STATS._entries[tmp_path] = stats
        asyncio.run(hurrier.close())
        assert DATASET_STATS.get_cached(tmp_path) is None
        assert str(tmp_path) not in REGISTERED
        np.testing.assert_array_equal(stats["min"], [[-2, -1], [0, 1]])
    finally:
        REGISTERED.pop(str(tmp_path), None)
        parent.close()
        worker.close()


def test_http_viewer_embeds_before_cache_waits(tmp_path, monkeypatch):
    import ctapdash.webapp as webapp

    request = SimpleNamespace(query_params={"participant": "p"})
    dataset = SimpleNamespace(
        source_path=tmp_path, participant="p", get_step_sets=lambda **kwargs: []
    )
    monkeypatch.setattr(
        webapp,
        "participant_context",
        lambda *args, **kwargs: {"source": "s", "participant": "p", "step_sets": []},
    )
    monkeypatch.setattr(
        ObservationData, "from_request", lambda *args, **kwargs: dataset
    )
    metadata = AsyncMock()
    stats = AsyncMock()
    monkeypatch.setattr(webapp, "_wait_metadata", metadata)
    monkeypatch.setattr(DATASET_STATS, "get", stats)
    monkeypatch.setattr(webapp, "bokeh_document", lambda *args, **kwargs: "embedded")
    monkeypatch.setattr(
        webapp.templates, "TemplateResponse", lambda *args, **kwargs: kwargs["context"]
    )
    assert (
        asyncio.run(webapp.venn_time_series(request))["venn_time_series"] == "embedded"
    )
    metadata.assert_not_awaited()
    stats.assert_not_awaited()
