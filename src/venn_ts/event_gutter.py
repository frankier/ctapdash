"""Project individual event occurrences through the waveform comparison domain."""

from bisect import bisect_left
from collections import defaultdict

from bokeh.core.properties import Float, Int, List, String, Tuple
from bokeh.models import Renderer

from ctapdash.io.eeglab.events import number


class EventGutter(Renderer):
    # Display time, lane, comparison side, source event row, type index.
    domain_start = Float(default=0)
    marks = List(Tuple(Float, Int, Int, Int, Int), default=[])
    durations = List(Tuple(Float, Float, Int), default=[])
    # Display interval, lane, side, epoch.
    bands = List(Tuple(Float, Float, Int, Int, Int), default=[])
    lanes = List(String, default=[])
    types = List(String, default=[])
    picked = List(Tuple(Int, Int), default=[])
    picked_epoch = List(Int, default=[])
    epoch = List(Int, default=[])


def project(domain, facet, types, epoch_picker, selected, *, sides=None):
    type_index = {label: i for i, label in enumerate(types)}
    sides = list(range(len(domain.sources))) if sides is None else sides
    lanes = {"shared": [""], "step": ["ABC"[s] for s in sides], "type": types}[
        facet
    ].copy()
    if not sides:
        lanes = []
    marks = []
    durations = []
    intervals = defaultdict(list)
    for segment in domain.segments:
        for side, source in enumerate(domain.sources):
            choices = segment.choices(side)
            start = segment.display_start
            stop = start + segment.count * domain.interval
            if epoch_picker and source.is_epoched:
                for epoch in choices:
                    pieces = intervals[side, epoch]
                    if pieces and abs(pieces[-1][1] - start) < domain.interval * 1e-5:
                        pieces[-1][1] = stop
                    else:
                        pieces.append([start, stop])
            if side not in sides:
                continue
            epoch = segment.selected(side)
            if selected:
                if side != selected[0] or selected[1] not in choices:
                    continue
                epoch = selected[1]
            if epoch is None:
                continue
            metadata = source.recording.event_metadata
            offsets = metadata.offsets.get(epoch, ())
            first = round(
                (segment.original_start - source.segments[epoch].time_start)
                / domain.interval
            )
            lower = -0.5 if first == 0 and not source.is_epoched else first
            last = first + segment.count
            for offset, index in offsets[
                bisect_left(metadata.ends.get(epoch, ()), lower) : bisect_left(
                    offsets, (last,)
                )
            ]:
                record = metadata.rows[index]
                kind = type_index.get(str(record["type"]))
                if kind is None:
                    continue
                lane = (
                    sides.index(side)
                    if facet == "step"
                    else kind
                    if facet == "type"
                    else 0
                )

                duration = number(record.get("duration")) or 0
                if types[kind] == "boundary":
                    duration = 0
                time = start + (offset - first) * domain.interval
                if offset >= lower:
                    marks.append((time, lane, side, index, kind))
                end = min(offset + duration, last)
                if end > max(first, offset):
                    durations.append(
                        (
                            max(start, time),
                            start + (end - first) * domain.interval,
                            lane,
                        )
                    )
    bands = []
    for side in range(len(domain.sources)):
        # Overlapping epochs get distinct strips so every choice can be clicked.
        ends = []
        first_lane = len(lanes)
        pieces = sorted(
            (a, b, epoch)
            for (s, epoch), spans in intervals.items()
            if s == side
            for a, b in spans
        )
        for a, b, epoch in pieces:
            lane = next((i for i, end in enumerate(ends) if end <= a), len(ends))
            if lane == len(ends):
                ends.append(b)
                lanes.append(f"{'ABC'[side]} epochs")
            ends[lane] = b
            bands.append((a, b, first_lane + lane, side, epoch))
    # All duration bars on one lane share a colour. Send each covered interval
    # once; individual event identity and duration remain in the record index.
    merged = []
    for lane, start, end in sorted((lane, a, b) for a, b, lane in durations):
        if merged and merged[-1][2] == lane and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, lane])
    return sorted(marks), sorted(merged), bands, lanes
