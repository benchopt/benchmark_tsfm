"""Adapter-selection tests for ``BaseTSFMSolver.build_adapter``."""

import numpy as np
import torch

from benchmark_utils.adapters.forecast_residual import ForecastResidualAdapter
from benchmark_utils.adapters.linear_probe import LinearProbeAdapter
from benchmark_utils.base_solver import BaseTSFMSolver


class _ForecastAndEmbedSolver(BaseTSFMSolver):
    """Implements both capabilities, to pin the anomaly path order."""

    name = "DummyForecastAndEmbed"

    model_id = "dummy/model"

    def __init__(self):
        self.task = "anomaly_detection"
        self.X_train = [np.arange(64, dtype=np.float32)[:, None]]
        self.y_train = None
        self.meta = {"prediction_length": 8}

    @property
    def supported_tasks(self):
        return {"anomaly_detection"}

    def load_model(self, device, dtype):
        return None

    @property
    def quantile_levels(self):
        return (0.5,)

    def forecast_batch(self, inputs, covariates, prediction_length):
        # Last-value point forecast: residuals track the series variation.
        return [
            torch.full((prediction_length, t.shape[1], 1), float(t[-1, 0]))
            for t in inputs
        ]

    def embed_batch(self, inputs):
        return [torch.zeros(4) for _ in inputs]


class _EmbedOnlySolver(BaseTSFMSolver):
    name = "DummyEmbedOnly"

    model_id = "dummy/model"

    def __init__(self):
        self.task = "anomaly_detection"
        self.X_train = [np.arange(64, dtype=np.float32)[:, None]]
        self.y_train = None
        self.meta = {"prediction_length": 8}

    @property
    def supported_tasks(self):
        return {"anomaly_detection"}

    def load_model(self, device, dtype):
        return None

    def embed_batch(self, inputs):
        return [torch.zeros(4) for _ in inputs]


def test_anomaly_prefers_forecast_residual_for_forecast_capable_solver():
    solver = _ForecastAndEmbedSolver.get_instance()
    adapter = solver.build_adapter("anomaly_detection", None)
    assert isinstance(adapter, ForecastResidualAdapter)

    # Point-level scores: they vary along the series, unlike the
    # one-score-per-series broadcast of the embed path.
    x = np.sin(np.arange(256, dtype=np.float32) / 8.0)[:, None]
    scores = adapter.predict(x)
    assert scores.shape == (256,)
    assert np.ptp(scores) > 0


def test_anomaly_keeps_embed_probe_for_embed_only_solver():
    solver = _EmbedOnlySolver.get_instance()
    adapter = solver.build_adapter("anomaly_detection", None)
    assert isinstance(adapter, LinearProbeAdapter)
