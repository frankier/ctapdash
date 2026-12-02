"""Preserve original EEGLAB event records and their within-epoch coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np


def records(table, key):
    if isinstance(table, dict):
        if not table:
            return []
        if np.isscalar(table[key]):
            return [table]
        return [
            dict(zip(table, row, strict=True))
            for row in zip(*table.values(), strict=True)
        ]
    return list(table)


def number(value):
    try:
        result = float(value)
        return result if isfinite(result) else None
    except TypeError, ValueError:
        return None


def reference(value, length):
    index = number(value)
    if index is not None and index.is_integer() and 1 <= index <= length:
        return int(index) - 1
    return None


@dataclass
class EventMetadata:
    rows: list
    epochs: list
    originals: list
    # Sorted (sample offset from segment start, event row index) per epoch.
    offsets: dict
    # Prefix maximum end sample allows intervals crossing a piece to be found.
    ends: dict

    @classmethod
    def from_eeg(cls, eeg):
        rows = records(eeg.get("event", []), "latency")
        epochs = records(eeg.get("epoch", []), "eventtype")
        originals = records(eeg.get("urevent", []), "latency")
        relative = {}
        for epoch, record in enumerate(epochs):
            ids = np.atleast_1d(record.get("event", []))
            times = np.atleast_1d(record.get("eventlatency", []))
            for event_id, time in zip(ids, times):
                index = reference(event_id, len(rows))
                ms = number(time)
                if index is not None and ms is not None:
                    relative[index] = (epoch, (ms / 1000 - eeg.xmin) * eeg.srate)
        offsets = defaultdict(list)
        for index, row in enumerate(rows):
            sample = number(row.get("latency"))
            epoch = reference(row.get("epoch"), eeg.trials)
            if index in relative:
                epoch, offset = relative[index]
            elif sample is None:
                continue
            elif eeg.trials == 1:
                epoch, offset = 0, sample - 1
            elif epoch is not None:
                offset = sample - 1 - epoch * eeg.pnts
            else:
                continue
            # EEGLAB can mark a cut half a sample before the first raw sample.
            lower = -0.5 if eeg.trials == 1 and row.get("type") == "boundary" else 0
            if lower <= offset < eeg.pnts:
                offsets[epoch].append((offset, index))
        ends = {}
        for epoch, points in offsets.items():
            points.sort()
            durations = (
                0
                if str(rows[i]["type"]) == "boundary"
                else number(rows[i].get("duration")) or 0
                for _, i in points
            )
            ends[epoch] = np.maximum.accumulate(
                [
                    offset + max(0, duration)
                    for (offset, _), duration in zip(points, durations)
                ]
            )
        return cls(rows, epochs, originals, dict(offsets), ends)
