"""Tests for the event-detection adapters' box <-> per-position conversions."""

import numpy as np

from benchmark_utils.base_solver import (
    _events_to_labels,
    _labels_to_events,
    _TimeEmbedEventAdapter,
)
from benchmark_utils.metrics import map_iou

# Two classes; one event of each: [start_norm, width_norm, *one_hot].
EVENTS = np.array([[0.1, 0.2, 1, 0], [0.6, 0.1, 0, 1]], dtype=np.float32)


def test_events_labels_round_trip():
    labels = _events_to_labels(EVENTS, 20)
    assert labels.tolist() == [0, 0, 1, 1, 1, 1] + [0] * 6 + [2, 2] + [0] * 6
    proba = np.eye(3)[labels]  # (20, 1 + K) one-hot probabilities
    np.testing.assert_allclose(_labels_to_events(proba), EVENTS)


def test_no_events():
    assert _events_to_labels(np.zeros((0, 4)), 5).tolist() == [0] * 5
    assert _labels_to_events(np.eye(3)[[0, 0, 0]]).shape == (0, 4)


class _FakeSolver:
    """Time embedding at half the input resolution that encodes the input."""

    def time_embed(self, x):
        return [np.repeat(s[::2], 2, axis=1) for s in x]  # (T // 2, 2C)


def test_time_embed_event_adapter():
    T = 40
    labels = _events_to_labels(EVENTS, T)
    x = np.eye(3, dtype=np.float32)[labels]  # signal that reveals the class
    adapter = _TimeEmbedEventAdapter(_FakeSolver()).fit([x, x], [EVENTS, EVENTS])
    pred = adapter.predict(x)
    assert pred.shape == (2, 4)
    assert map_iou([EVENTS], [pred]) == 1.0
