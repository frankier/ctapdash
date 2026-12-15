import asyncio
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr
from bokeh.document import Document
from bokeh.models import (
    CheckboxButtonGroup,
    CustomAction,
    Dialog,
    PanTool,
    RangeSlider,
    Select as BkSelect,
)
from bokeh.models.renderers import GlyphRenderer

from ctapdash.io import paths
from ctapdash.io.xarray import load_xarray, save_xarray
from ctapdash.config import SETTINGS
from venn_ts.renderer import VennTimeSeriesRenderer
from venn_ts.channel_selector import ChannelSelector


def test_comparison_channel_geometry_modes():
    from venn_ts.plot import _comparison_channel_geometry

    extrema = [(-1, 1, -3, 2), (-2, 2, -1, 1)]

    overplot, overplot_range = _comparison_channel_geometry(extrema, "overplot")
    assert overplot_range == (0.0, 2.0)
    assert overplot[0]["outside"] is True
    assert (
        overplot[0]["actual_min"] * overplot[0]["scale"] + overplot[0]["offset"] < 1.1
    )

    stretch, stretch_range = _comparison_channel_geometry(extrema, "stretch")
    assert stretch_range[1] > overplot_range[1]
    first_low = stretch[0]["actual_min"] * stretch[0]["scale"] + stretch[0]["offset"]
    second_high = stretch[1]["actual_max"] * stretch[1]["scale"] + stretch[1]["offset"]
    assert first_low > second_high

    normalized, normalized_range = _comparison_channel_geometry(extrema, "normalize")
    assert normalized_range == overplot_range
    for item in normalized:
        mapped_span = (item["actual_max"] - item["actual_min"]) * item["scale"]
        assert mapped_span == pytest.approx(0.8)


def test_comparison_view_uses_one_canvas_figure_with_overlaid_layers(
    tmp_path, monkeypatch
):
    from venn_ts.range_series import RecordingTileSource
    from venn_ts import venn_time_series_bokeh

    original_isel = xr.DataArray.isel

    def metadata_only_isel(array, *args, **kwargs):
        if "ch" in array.dims and "time" in array.dims:
            pytest.fail("Plot setup read recording or pyramid values")
        return original_isel(array, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", metadata_only_isel)
    monkeypatch.setattr(
        RecordingTileSource,
        "finite_extrema",
        lambda *args: pytest.fail("Plot setup scanned extrema"),
    )

    from ctapdash.io.eeglab.events import EventMetadata

    class FakeRecording:
        event_metadata = EventMetadata([], [], [], {}, {})
        ch_names = [f"Ch{index}" for index in range(8)]

        def __init__(self, offset):
            self.offset = offset

        def mmap(self, *, return_xarray=False):
            times = np.arange(1400 + self.offset, dtype=float) * 0.001
            values = (
                np.vstack(
                    [np.sin(times + index / 10) for index in range(len(self.ch_names))]
                )
                + self.offset
            )
            return xr.DataArray(
                values, coords=(self.ch_names, times), dims=("ch", "time")
            )

    steps = []
    for number in (1, 2):
        step = tmp_path / f"{number:02d}_step"
        step.mkdir()
        (step / "p.set").touch()
        steps.append((number, step))
    dataset = paths.ObservationData(tmp_path, "p", "fake")
    dataset.get_step_sets = lambda **kwargs: steps

    def fake_source(path, *, recording_data=None):
        offset = int(Path(path).parent.name[:2])
        return RecordingTileSource(path, recording=FakeRecording(offset))

    stats = xr.Dataset(
        {
            "min": (("recording", "channel"), np.zeros((2, 8))),
            "max": (("recording", "channel"), np.full((2, 8), 4.0)),
        },
        coords={
            "channel": FakeRecording.ch_names,
            "participant": ("recording", ["p", "p"]),
            "step": ("recording", [1, 2]),
        },
    )
    with (
        patch("ctapdash.io.stats_cache.DATASET_STATS.get_cached", return_value=stats),
        patch(
            "ctapdash.channels.participant_channel_metadata",
            return_value={
                "channels": [
                    {"name": name, "type": "EEG"} for name in FakeRecording.ch_names
                ],
                "bads": {"1": [], "2": []},
            },
        ),
        patch.object(
            paths.ObservationData,
            "from_bokeh_doc",
            classmethod(lambda cls, doc: dataset),
        ),
        patch(
            "venn_ts.range_series.RecordingTileSource",
            side_effect=fake_source,
        ),
    ):
        doc = Document()
        venn_time_series_bokeh(doc)
        (prepare,) = doc.session_callbacks
        asyncio.run(prepare.callback())
        (publish,) = doc.session_callbacks
        publish.callback()

    figure = doc.get_model_by_name("comparison-plot")
    custom = list(figure.select({"type": VennTimeSeriesRenderer}))
    glyphs = list(figure.select({"type": GlyphRenderer}))
    layer_control = doc.roots[0].select_one({"type": CheckboxButtonGroup})
    # The view starts with lines disabled; enable them so that both layers
    # are overlaid for the rest of the test.
    assert layer_control.active == [0]
    layer_control.active = [0, 1]
    channel_choice = doc.select_one({"type": ChannelSelector})
    channel_toggle = doc.get_model_by_name("channel-dialog-toggle")
    channel_dialog = doc.select_one({"type": Dialog})
    scrollbars = list(doc.roots[0].select({"type": RangeSlider}))
    scrollbars_by_orientation = {
        scrollbar.orientation: scrollbar for scrollbar in scrollbars
    }
    assert figure.yaxis[0].axis_label is None
    assert figure.output_backend == "canvas"
    assert figure.min_height == 180
    assert figure.sizing_mode == "stretch_both"
    assert (figure.y_range.start, figure.y_range.end) == (0, 8)
    assert figure.x_range.min_interval == pytest.approx(0.075)
    assert len(custom) == 1
    assert custom[0].channel_tile_size == 4
    assert custom[0].amplitude_scales == pytest.approx([0.2] * 8)
    assert custom[0].sample_count == 1402
    assert len(glyphs) == 3
    overlay_glyphs = [glyph for glyph in glyphs if glyph.name is not None]
    assert all(glyph.level == "overlay" for glyph in overlay_glyphs)
    assert all(
        glyph.data_source in {custom[0].line_source_a, custom[0].line_source_b}
        for glyph in overlay_glyphs
    )
    guides = next(
        glyph for glyph in glyphs if glyph.glyph.__class__.__name__ == "HSpan"
    )
    guide_toggle = doc.get_model_by_name("guides-toggle")
    axis = figure.yaxis[0]
    assert guides.level == "underlay"
    assert custom[0].level == "glyph"
    assert guides.visible is True
    assert axis.avoid_overlap is True
    # These channels span 0–4: the lower guide coincides with the channel
    # name (zero), while the upper guide gets its amplitude label.
    assert axis.major_label_overrides[7.1] == "Ch0"
    assert axis.major_label_overrides[7.9] == "4"
    guide_toggle.active = False
    assert guides.visible is False
    assert axis.major_label_overrides == axis.channel_labels
    guide_toggle.active = True
    assert guides.visible is True
    assert axis.major_label_overrides[7.9] == "4"
    assert layer_control.labels == ["Venn", "Lines"]
    assert layer_control.active == [0, 1]
    assert channel_dialog.visible is False
    assert channel_dialog.close_action == "hide"
    assert channel_toggle.label == "Select channels"
    channel_toggle.active = True
    assert channel_dialog.visible is True
    assert channel_toggle.label == "Select channels"
    channel_dialog.visible = False
    assert channel_toggle.active is False
    assert {scrollbar.orientation for scrollbar in scrollbars} == {
        "horizontal",
        "vertical",
    }
    assert scrollbars_by_orientation["horizontal"].value == pytest.approx((0, 1.402))
    assert scrollbars_by_orientation["vertical"].value == (0, 8)
    assert scrollbars_by_orientation["vertical"].direction == "rtl"
    assert scrollbars_by_orientation["vertical"].sizing_mode == "fixed"
    assert doc.get_model_by_name("align-range-navigation") is not None
    time_minimap = doc.get_model_by_name("time-minimap")
    channel_minimap = doc.get_model_by_name("channel-minimap")
    assert time_minimap.x_range is not figure.x_range
    assert channel_minimap.width == 65
    assert channel_minimap.yaxis[0].truncate_labels is True
    assert channel_minimap.yaxis[0].avoid_overlap is True
    assert channel_minimap.y_range is not figure.y_range
    assert (time_minimap.x_range.start, time_minimap.x_range.end) == pytest.approx(
        (0, 1.402)
    )
    assert (channel_minimap.y_range.start, channel_minimap.y_range.end) == (0, 8)
    assert not list(figure.select({"type": PanTool}))
    layer_control.active = [1]
    assert custom[0].venn_visible is False
    assert custom[0].lines_visible is True
    layer_control.active = [0]
    assert custom[0].venn_visible is True
    assert custom[0].lines_visible is False

    actions = list(figure.select({"type": CustomAction}))
    assert {action.description for action in actions} == {
        "+1 channel",
        "-1 channel",
        "Fullscreen",
    }
    channel_actions = [action for action in actions if "channel" in action.description]
    assert all(
        action.icon.startswith("data:image/svg+xml;base64,")
        for action in channel_actions
    )
    assert figure.toolbar.stylesheets == []
    toolbar_resizer = doc.get_model_by_name("toolbar-button-resizer")
    assert toolbar_resizer.args["toolbar"] is figure.toolbar
    assert 'setProperty("--button-width", "40px", "important")' in toolbar_resizer.code
    assert 'setProperty("width", "40px", "important")' in toolbar_resizer.code
    vertical_css = "\n".join(
        stylesheet.css
        for stylesheet in scrollbars_by_orientation["vertical"].stylesheets
    )
    assert "padding: 0 !important" in vertical_css
    assert "height: 100% !important" in vertical_css
    assert "top: auto !important" in vertical_css
    assert "bottom: var(--handle-right) !important" in vertical_css
    fullscreen = next(
        action for action in actions if action.description == "Fullscreen"
    )
    fullscreen_frame = fullscreen.callback.args["viewer_frame"]
    assert fullscreen_frame.min_height is None
    assert fullscreen_frame.sizing_mode == "stretch_both"
    assert len(list(fullscreen_frame.select({"type": RangeSlider}))) == 2
    sidebar_toggle = doc.get_model_by_name("sidebar-toggle")
    normal_sidebar_open = doc.get_model_by_name("normal-sidebar-open")
    fullscreen_sidebar_open = doc.get_model_by_name("fullscreen-sidebar-open")
    assert sidebar_toggle.active is True
    assert sidebar_toggle.label == "« Hide controls"
    assert normal_sidebar_open.active is True
    assert fullscreen_sidebar_open.active is False
    assert (
        sidebar_toggle.js_property_callbacks["change:active"][0]
        .args["controls_sidebar"]
        .visible
        is True
    )

    figure.x_range.start, figure.x_range.end = 0.4, 1.2
    figure.y_range.start, figure.y_range.end = 3.0, 7.0
    plotting_mode = next(
        select
        for select in doc.roots[0].select({"type": BkSelect})
        if "normalize"
        in {
            option[0] if isinstance(option, tuple) else option
            for option in select.options
        }
    )
    guide_toggle.active = False
    plotting_mode.value = "normalize"
    rebuilt = doc.get_model_by_name("comparison-plot")
    assert rebuilt.yaxis[0].major_label_overrides == rebuilt.yaxis[0].channel_labels
    assert not next(
        glyph
        for glyph in rebuilt.renderers
        if isinstance(glyph, GlyphRenderer)
        and glyph.glyph.__class__.__name__ == "HSpan"
    ).visible
    assert (rebuilt.x_range.start, rebuilt.x_range.end) == pytest.approx((0.4, 1.2))
    assert (rebuilt.y_range.start, rebuilt.y_range.end) == pytest.approx((3.0, 7.0))

    step_a = doc.get_model_by_name("step-a")
    step_a.value = "2"
    rebuilt = doc.get_model_by_name("comparison-plot")
    assert (rebuilt.x_range.start, rebuilt.x_range.end) == pytest.approx((0.4, 1.2))
    assert (rebuilt.y_range.start, rebuilt.y_range.end) == pytest.approx((3.0, 7.0))

    channel_choice.value = channel_choice.value[:-1]
    rebuilt = doc.get_model_by_name("comparison-plot")
    assert (rebuilt.x_range.start, rebuilt.x_range.end) == pytest.approx((0.4, 1.2))
    assert rebuilt.y_range.end - rebuilt.y_range.start == pytest.approx(4.0)


@pytest.fixture
def pyramid_source(tmp_path):
    """A fake source directory holding one step with a 2-level pyramid."""
    step = tmp_path / "01_test"
    step.mkdir()
    (step / "p.set").write_text("")

    rng = np.random.default_rng(0)
    t = np.linspace(0, 100, 100_000)
    chs = [f"Fp{i}" for i in range(8)]
    data = rng.normal(0, 50, (8, 100_000))
    levels = {}
    for factor in (1, 10):
        sl = slice(None, None, factor)
        levels[f"factor_{factor}"] = xr.Dataset(
            {"data": (("ch", "time"), data[:, sl])},
            coords={"ch": chs, "time": t[sl]},
        )
    save_xarray(xr.DataTree.from_dict(levels), step / "p.set.pyramid")

    SETTINGS.sources["fake"] = str(tmp_path)
    yield tmp_path
    del SETTINGS.sources["fake"]


def test_pyramid_groups_finest_to_coarsest(pyramid_source):
    from ctapdash.io.pyramid import _pyramid_groups

    ts_dt = load_xarray(pyramid_source / "01_test" / "p.set.pyramid")
    assert _pyramid_groups(ts_dt) == ("/factor_1", "/factor_10")
