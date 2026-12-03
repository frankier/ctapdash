"""Event filters and the dockable, on-demand EEGLAB record inspector."""

import json
from collections import Counter
from html import escape

import numpy as np
from bokeh.core.properties import Instance
from bokeh.layouts import column, row
from bokeh.models import (
    Button,
    CheckboxGroup,
    ColumnDataSource,
    DataTable,
    Div,
    InlineStyleSheet,
    Select,
    TableColumn,
)
from workingtitle.bokeh.panels import PlacementSelector
from workingtitle.bokeh.widgets import checkbox, control_group, enabled

from ctapdash.io.eeglab.events import reference
from venn_ts.event_gutter import EventGutter, project


def fields(title, record):
    def serialize(value):
        return (
            value.tolist()
            if isinstance(value, (np.ndarray, np.generic))
            else str(value)
        )

    lines = []
    for key, value in record.items():
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value, default=serialize, ensure_ascii=False)
        )
        lines.append(
            f"<tr><th align='left'>{escape(str(key))}</th><td>{escape(text)}</td></tr>"
        )
    return f"<h4>{escape(title)}</h4><table>{''.join(lines)}</table>"


class EventChoiceTable(DataTable):
    gutter = Instance(EventGutter)


class EventInspector:
    def __init__(self, plot_holder):
        self.placement = PlacementSelector(
            ("sidebar", "bottom"), name="event-placement"
        )
        close = Button(label="Close", width=65)
        self.back = Button(label="Back to matching events", visible=False)
        self.gutter = None
        self.detail_range = []
        self.highlight = checkbox(
            "highlight event on EEG trace", checked=True, visible=False
        )
        self.highlight.on_change(
            "active", lambda attr, old, new: self.update_highlight()
        )
        self.body = column(sizing_mode="stretch_width")
        self.panel = column(
            row(self.placement.widget, close),
            self.back,
            self.highlight,
            self.body,
            visible=False,
            width=320,
            sizing_mode="stretch_height",
            styles={"overflow": "auto", "overflow-wrap": "anywhere"},
            name="event-inspector",
        )
        self.side = row(plot_holder, self.panel, sizing_mode="stretch_both")
        self.layout = column(self.side, sizing_mode="stretch_both")
        close.on_click(self.close)
        self.back.on_click(self.show_matches)
        self.placement.on_change(self.place)
        self.matches = []

    def place(self, placement):
        if placement == "bottom":
            self.side.children.remove(self.panel)
            self.panel.update(width=None, height=230, sizing_mode="stretch_width")
            self.layout.children.append(self.panel)
        else:
            self.layout.children.remove(self.panel)
            self.panel.update(width=320, height=None, sizing_mode="stretch_height")
            self.side.children.append(self.panel)

    def update_highlight(self):
        if self.gutter is not None:
            self.gutter.pinned = self.detail_range if enabled(self.highlight) else []

    def highlight_detail(self, bounds):
        self.detail_range = bounds
        self.highlight.visible = bool(bounds)
        self.update_highlight()

    def close(self):
        self.highlight_detail([])
        self.gutter = None
        self.panel.visible = False
        self.body.children = []
        self.matches = []

    def open(self, sources, steps, picked, gutter):
        self.gutter = gutter
        self.matches = []
        for side, index, start, end in dict.fromkeys(map(tuple, picked)):
            if not 0 <= side < len(sources):
                continue
            data = sources[side].recording.event_metadata
            if 0 <= index < len(data.rows):
                self.matches.append(
                    (f"{'ABC'[side]} · {steps[side]}", index, data, [start, end])
                )
        if self.matches:
            self.panel.visible = True
            if len(self.matches) == 1:
                self.detail(0)
            else:
                self.show_matches()

    def show_matches(self):
        self.highlight_detail([])
        self.back.visible = False
        values = dict(step=[], event=[], type=[], latency=[])
        bounds = []
        for step, index, data, extent in self.matches:
            bounds.append(extent)
            record = data.rows[index]
            for key, value in zip(
                values,
                (
                    step,
                    index + 1,
                    record["type"],
                    record["latency"],
                ),
                strict=True,
            ):
                values[key].append(str(value))
        source = ColumnDataSource({**values, "bounds": bounds})
        table = EventChoiceTable(
            gutter=self.gutter,
            source=source,
            columns=[TableColumn(field=k, title=k.capitalize()) for k in values],
            index_position=None,
            sizing_mode="stretch_width",
            height=min(250, 32 + 28 * len(self.matches)),
            editable=False,
        )
        source.selected.on_change(
            "indices", lambda attr, old, new: self.detail(new[0]) if new else None
        )
        self.body.children = [Div(text="<b>Choose an event</b>"), table]

    def detail(self, choice):
        step, index, data, bounds = self.matches[choice]
        self.highlight_detail(bounds)
        record = data.rows[index]
        html = fields(
            f"Step {step} · Event {index + 1}",
            {k: v for k, v in record.items() if k != "epoch"},
        )
        ref = reference(record.get("urevent"), len(data.originals))
        if ref is not None:
            html += fields(f"Original event {ref + 1}", data.originals[ref])
        self.back.visible = len(self.matches) > 1
        self.body.children = [Div(text=html, sizing_mode="stretch_width")]

    def open_epoch(self, step, source, epoch):
        self.highlight_detail([])
        self.matches = []
        self.back.visible = False
        epochs = source.recording.event_metadata.epochs
        record = epochs[epoch] if epoch < len(epochs) else {}
        segment = source.segments[epoch]
        html = fields(
            f"Step {step} · Epoch {epoch + 1}",
            {
                "Source segment start (s)": segment.time_start,
                "Samples": segment.sample_count,
            },
        ) + fields("Epoch fields", record)
        self.body.children = [Div(text=html, sizing_mode="stretch_width")]
        self.panel.visible = True


class EventTypeTable(DataTable):
    """Let every cell activate its row's native selection checkbox."""


class EventControls:
    def __init__(self, inspector):
        self.inspector = inspector
        self.show = checkbox("Show events", checked=True)
        self.facet = Select(
            title="Facet events by",
            options=[
                ("shared", "Shared gutter"),
                ("step", "Pipeline step"),
                ("type", "Event type"),
            ],
            value="shared",
        )
        self.only_epoch = checkbox("Filter events by epoch", disabled=True)
        self.selector = checkbox("Show epoch selector", checked=True)
        self.step_sets = CheckboxGroup(labels=[], active=[])
        self.hidden_steps = set()
        self.types = ColumnDataSource(data=dict(count=[], label=[]))
        self.type_table = EventTypeTable(
            source=self.types,
            columns=[
                TableColumn(field="count", title="Event count", width=43),
                TableColumn(field="label", title="Event type", width=90),
            ],
            selectable="checkbox",
            header_row=False,
            index_position=None,
            sortable=False,
            reorderable=False,
            scroll_to_selection=False,
            sizing_mode="stretch_width",
            margin=0,
            name="event-types",
        )
        button_options = dict(
            width_policy="min",
            margin=0,
            stylesheets=[InlineStyleSheet(css=".bk-btn { padding: 1px 5px; }")],
        )
        select_all = Button(label="Select all", **button_options)
        select_none = Button(label="Select none", **button_options)
        select_all.on_click(
            lambda: self.types.selected.update(
                indices=list(range(len(self.types.data["label"])))
            )
        )
        select_none.on_click(lambda: self.types.selected.update(indices=[]))
        self.group = control_group(
            "Events",
            column(
                self.show,
                self.facet,
                self.only_epoch,
                control_group("Show step sets", self.step_sets),
                control_group(
                    "Event types",
                    column(
                        row(select_all, select_none, spacing=4, margin=(0, 0, 6, 0)),
                        self.type_table,
                        width_policy="max",
                    ),
                ),
            ),
        )
        self.domain = None
        self.steps = ()
        self.excluded = set()
        self.show.on_change("active", self.changed)
        self.facet.on_change("value", self.changed)
        self.only_epoch.on_change("active", self.filter_epoch)
        self.selector.on_change("active", self.toggle_selector)
        self.step_sets.on_change("active", self.filter_steps)
        self.types.selected.on_change("indices", self.filter_types)

    def detach(self):
        self.domain = None
        self.inspector.close()

    def attach(self, plot, domain, steps):
        self.plot = plot
        previous = self.gutter.epoch if self.steps == tuple(steps) else []
        self.steps = tuple(steps)
        self.gutter = EventGutter(
            level="annotation", epoch=previous, domain_start=domain.start
        )
        plot.renderers.append(self.gutter)
        self.only_epoch.disabled = not any(s.is_epoched for s in domain.sources)
        if self.only_epoch.disabled:
            self.only_epoch.active = []
        self.unique_steps = list(dict.fromkeys(steps))
        self.step_sets.labels = [
            domain.sources[steps.index(step)].path.parent.name
            for step in self.unique_steps
        ]
        self.step_sets.active = [
            i
            for i, step in enumerate(self.unique_steps)
            if step not in self.hidden_steps
        ]
        self.type_counts = {
            step: Counter(
                str(record["type"])
                for record in domain.sources[
                    steps.index(step)
                ].recording.event_metadata.rows
            )
            for step in self.unique_steps
        }
        self.update_type_table()
        self.domain = domain
        self.gutter.on_change("picked_epoch", self.inspect_epoch)
        self.gutter.on_change("picked", self.inspect)
        self.refresh()

    def inspect(self, attr, old, picked):
        if picked and self.domain:
            self.inspector.open(self.domain.sources, self.steps, picked, self.gutter)
            self.gutter.picked = []

    def inspect_epoch(self, attr, old, pick):
        if not self.domain or len(pick) != 2:
            return
        side, epoch = pick
        if 0 <= side < len(self.steps):
            source = self.domain.sources[side]
            if source.is_epoched and 0 <= epoch < len(source.segments):
                self.gutter.epoch = pick
                self.inspector.open_epoch(
                    f"{'ABC'[side]} · {self.steps[side]}", source, epoch
                )
                if enabled(self.only_epoch):
                    self.refresh()
        self.gutter.picked_epoch = []

    def filter_epoch(self, attr, old, new):
        if new and not enabled(self.selector):
            self.selector.active = [0]
        else:
            self.refresh()

    def toggle_selector(self, attr, old, new):
        if not new and enabled(self.only_epoch):
            self.only_epoch.active = []
        else:
            self.refresh()

    def filter_steps(self, attr, old, new):
        if self.domain is not None:
            self.hidden_steps.difference_update(self.unique_steps)
            self.hidden_steps.update(
                step for i, step in enumerate(self.unique_steps) if i not in new
            )
            self.update_type_table()
            self.refresh()

    def update_type_table(self):
        counts = Counter()
        for step, step_counts in self.type_counts.items():
            for label, count in step_counts.items():
                counts[label] += count if step not in self.hidden_steps else 0
        labels = sorted(counts, key=lambda label: (-counts[label], label))
        self.updating_types = True
        try:
            self.types.data = dict(label=labels, count=[counts[t] for t in labels])
            self.types.selected.indices = [
                i for i, t in enumerate(labels) if t not in self.excluded
            ]
            self.type_table.height = min(
                224, 4 + len(labels) * self.type_table.row_height
            )
        finally:
            self.updating_types = False

    def filter_types(self, attr, old, new):
        if self.domain is not None and not self.updating_types:
            labels = self.types.data["label"]
            self.excluded.difference_update(labels)
            self.excluded.update(t for i, t in enumerate(labels) if i not in new)
            self.refresh()

    def changed(self, attr, old, new):
        self.refresh()

    def refresh(self):
        if self.domain is None:
            return
        show = enabled(self.show)
        picker = enabled(self.selector) and not self.only_epoch.disabled
        sides = (
            [i for i, step in enumerate(self.steps) if step not in self.hidden_steps]
            if show
            else []
        )
        self.gutter.visible = show or picker
        height = 0
        if self.gutter.visible:
            types = [
                self.types.data["label"][i] for i in sorted(self.types.selected.indices)
            ]
            marks, durations, bands, lanes = project(
                self.domain,
                self.facet.value,
                types,
                picker,
                self.gutter.epoch if enabled(self.only_epoch) else [],
                sides=sides,
            )
            self.gutter.update(
                marks=marks, durations=durations, bands=bands, lanes=lanes, types=types
            )
            height = min(114, len(lanes) * 19)
        self.plot.min_border_top = 29 + height
