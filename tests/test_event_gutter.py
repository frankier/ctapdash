from types import SimpleNamespace

import pytest
from mne.utils import Bunch

from ctapdash.io.eeglab.events import EventMetadata
from venn_ts.domain import ComparisonDomain
from venn_ts.event_controls import fields
from venn_ts.event_gutter import project
from venn_ts.range_series import RecordingSegment


def source(eeg, starts):
    metadata = EventMetadata.from_eeg(eeg)
    return SimpleNamespace(
        is_epoched=eeg.trials > 1,
        recording=SimpleNamespace(event_metadata=metadata),
        segments=[
            RecordingSegment(start, eeg.pnts, epoch=i) for i, start in enumerate(starts)
        ],
        sample_interval=1 / eeg.srate,
    )


def test_projection_keeps_fractional_onsets_and_epoch_membership():
    # The second epoch overlaps the first. Its response is hidden until paged or selected.
    ep = source(
        Bunch(
            trials=2,
            pnts=100,
            xmin=-0.25,
            srate=100,
            event=[
                dict(type=t, latency=n, epoch=e)
                for t, n, e in [
                    ("cue", 1, 1),
                    ("target", 26, 1),
                    ("cue", 101, 2),
                    ("response", 127.5, 2),
                ]
            ],
            epoch=[
                dict(event=[1, 2], eventtype=["cue", "target"], eventlatency=[-250, 0]),
                dict(
                    event=[3, 4], eventtype=["cue", "response"], eventlatency=[-250, 15]
                ),
            ],
        ),
        [0, 0.5],
    )
    raw = source(
        Bunch(
            trials=1,
            pnts=200,
            srate=100,
            event=[
                dict(type="cue", latency=1, duration=120),
                dict(type="boundary", latency=51.5, duration=20),
            ],
        ),
        [0],
    )
    types = ["cue", "target", "response", "boundary"]
    d = ComparisonDomain([raw, ep])
    marks, durations, bands, lanes = project(d, "step", types, True, [])
    assert [(m[0], m[1]) for m in marks] == [(0, 0), (0, 1), (0.25, 1), (0.505, 0)]
    assert sum(end - start for start, end, _ in durations) == pytest.approx(1.2)
    assert len(bands) == 2 and len(lanes) == 4
    selected = project(d, "type", types, True, [1, 1])[0]
    assert [m[0] for m in selected] == pytest.approx([0.5, 0.765])
    assert [m[1] for m in selected] == [0, 2]
    # The repeated intersection displays both occurrences in their own pieces.
    repeated = project(
        ComparisonDomain([raw, ep], "intersection"), "shared", ["response"], False, []
    )[0]
    assert len(repeated) == 1
    assert repeated[0][0] == pytest.approx(1.265)


def test_empty_event_table_and_inspector_escaping():
    data = EventMetadata.from_eeg(Bunch(trials=3, pnts=10, srate=100))
    assert data.rows == [] and data.offsets == {}
    html = fields("Original event", {"type": "<script>", "conditions": ["one", "two"]})
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "one" in html and "two" in html


def test_edge_cut_keeps_distinct_onset_and_has_no_duration_bar():
    raw = source(
        Bunch(
            trials=1,
            pnts=10,
            srate=100,
            event=[
                dict(type="boundary", latency=0.5, duration=100),
                dict(type="go", latency=1, duration=0),
            ],
        ),
        [0],
    )
    marks, durations, _, _ = project(
        ComparisonDomain([raw]), "shared", ["boundary", "go"], False, []
    )
    assert [mark[0] for mark in marks] == [-0.005, 0]
    assert durations == []
