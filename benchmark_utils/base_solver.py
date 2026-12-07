"""Abstract base solver for Time Series Foundation Models (TSFM)."""

from abc import abstractmethod
from typing import Any, Literal, Sequence

import numpy as np
import scipy.signal
import torch
from benchopt import BaseSolver
from sklearn.linear_model import LogisticRegression, Ridge

from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.adapters.forecast_residual import ForecastResidualAdapter
from benchmark_utils.adapters.linear_probe import LinearProbeAdapter
from benchmark_utils.covariates import Covariates
from benchmark_utils.inputs import ForecastInput
from benchmark_utils.outputs import ForecastOutput
from benchmark_utils.windowing import windows_by_distance_to_end

TaskType = Literal[
    "forecasting", "classification", "anomaly_detection", "event_detection"
]


# ---------------------------------------------------------------------------
# Private adapter / encoder helpers used by build_adapter defaults
# ---------------------------------------------------------------------------


def to_length(series, length):
    """A ``(T, C)`` series resampled to ``length`` steps, band-limited (FFT).

    For the models that need one input length per dataset.
    """
    x = np.asarray(series, dtype=np.float32)
    if len(x) == length:
        return x
    return scipy.signal.resample(x, length, axis=0).astype(np.float32)


def embed_in_batches(inputs, embed, batch_size):
    """Run ``embed`` on stacks of equal-shape inputs, in the order of ``inputs``.

    ``embed`` maps a ``(B, T, C)`` tensor to ``B`` outputs. When a stack runs
    out of GPU memory, the batch size of its shape is halved for the rest.
    """
    groups = {}
    for i, x in enumerate(inputs):
        groups.setdefault(tuple(x.shape), []).append(i)
    results = [None] * len(inputs)
    for idxs in groups.values():
        size = batch_size
        while idxs:
            chunk = idxs[:size]
            try:
                outputs = embed(torch.stack([inputs[i] for i in chunk]))
            except torch.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
                torch.cuda.empty_cache()
                size = len(chunk) // 2
                continue
            for i, out in zip(chunk, outputs):
                results[i] = out
            idxs = idxs[len(chunk) :]
    return results


class _SolverForecastAdapter(BaseTSFMAdapter):
    """Wraps BaseTSFMSolver.forecast() as a BaseTSFMAdapter."""

    def __init__(self, solver: "BaseTSFMSolver") -> None:
        self.solver = solver

    def predict(
        self, x: ForecastInput, prediction_length: int | None = None
    ) -> ForecastOutput:
        horizon = prediction_length or self.solver.meta.get("prediction_length", 1)
        return self.solver.forecast(x, horizon, self.solver.quantile_levels)


class _SolverEmbedEncoder:
    """Wraps BaseTSFMSolver.embed() as a flat encoder for LinearProbeAdapter."""

    def __init__(self, solver: "BaseTSFMSolver") -> None:
        self.solver = solver

    def encode(self, X: np.ndarray | list) -> np.ndarray:
        # X: list of (T_i, C) / (T_i,), or array (B, T, C) / (T, C) / (T,)
        if isinstance(X, list):
            return self.solver.embed(X)
        X = np.asarray(X, dtype=np.float32)
        if X.ndim <= 2:
            return self.solver.embed([X])  # single series
        return self.solver.embed(list(X))  # batch


class _SolverTimeEmbedPooledEncoder:
    """Wraps BaseTSFMSolver.time_embed() with mean pooling for LinearProbeAdapter."""

    CHUNK_VALUES = 2**21  # input values (T * C) per time_embed call

    def __init__(self, solver: "BaseTSFMSolver") -> None:
        self.solver = solver

    def encode(self, X: np.ndarray | list) -> np.ndarray:
        # X: list of (T_i, C) / (T_i,), or array (B, T, C) / (T, C) / (T,)
        if isinstance(X, list):
            series_list = X
        else:
            X = np.asarray(X, dtype=np.float32)
            series_list = [X] if X.ndim <= 2 else list(X)
        # Pooled chunk by chunk, sized on the input values: the per-patch
        # embeddings of many long or many-channel series do not fit in memory.
        chunk_id = np.cumsum([np.size(x) for x in series_list]) // self.CHUNK_VALUES
        pooled = []
        for c in np.unique(chunk_id):
            chunk = [series_list[i] for i in np.flatnonzero(chunk_id == c)]
            pooled.extend(emb.mean(axis=0) for emb in self.solver.time_embed(chunk))
        return np.stack(pooled, axis=0)  # (B, D)


class _WindowedForecastAdapter(BaseTSFMAdapter):
    """Point forecast via embed on sliding windows + ridge regression.

    Builds (window_embedding → next_H_values) training pairs from the
    training series, then at inference embeds the last ``window_size``
    timesteps before each cutoff and predicts the next ``prediction_length``
    values. Always outputs a single quantile at 0.5 (point forecast).
    """

    def __init__(
        self, solver: "BaseTSFMSolver", window_size: int, prediction_length: int
    ) -> None:
        self.solver = solver
        self.window_size = window_size
        self.prediction_length = prediction_length
        self._head: Ridge | None = None

    def fit(
        self, X_train: Sequence[np.ndarray], y_train: Any = None
    ) -> "_WindowedForecastAdapter":
        windows, targets = [], []
        for series in X_train:
            series = np.asarray(series, dtype=np.float32)
            if series.ndim == 1:
                series = series[:, None]
            T, C = series.shape
            for t in range(self.window_size, T - self.prediction_length + 1):
                windows.append(series[t - self.window_size : t])
                targets.append(series[t : t + self.prediction_length].flatten())

        if not windows:
            return self
        embs = self.solver.embed(windows)  # (N, D)
        self._head = Ridge().fit(embs, np.stack(targets))  # targets: (N, H*C)
        return self

    def predict(
        self, x: ForecastInput, prediction_length: int | None = None
    ) -> ForecastOutput:
        # Ignore prediction_length override — trained for a fixed horizon.
        H = self.prediction_length
        windows, layout, per_series_shape = [], [], []

        for series_idx, (series, cutoffs) in enumerate(zip(x.x, x.cutoff_indexes)):
            series = np.asarray(series, dtype=np.float32)
            if series.ndim == 1:
                series = series[:, None]
            _, C = series.shape
            per_series_shape.append((C, len(cutoffs)))
            for cutoff_idx, cutoff in enumerate(cutoffs):
                hist = series[:cutoff]
                if len(hist) >= self.window_size:
                    window = hist[-self.window_size :]
                else:
                    pad = np.zeros(
                        (self.window_size - len(hist), hist.shape[1]), dtype=np.float32
                    )
                    window = np.concatenate([pad, hist], axis=0)
                windows.append(window)
                layout.append((series_idx, cutoff_idx))

        if not windows or self._head is None:
            return ForecastOutput(quantiles=[], quantile_levels=(0.5,))

        embs = self.solver.embed(windows)  # (N, D)
        preds = self._head.predict(embs)  # (N, H*C)

        per_series = [
            np.empty((n_cutoffs, H, C, 1), dtype=np.float32)
            for C, n_cutoffs in per_series_shape
        ]
        for i, (series_idx, cutoff_idx) in enumerate(layout):
            C = per_series_shape[series_idx][0]
            per_series[series_idx][cutoff_idx, :, :, 0] = preds[i].reshape(H, C)

        return ForecastOutput(quantiles=per_series, quantile_levels=(0.5,))


def _events_to_labels(events: np.ndarray, n_positions: int) -> np.ndarray:
    """Rasterise event boxes onto a grid of ``n_positions`` cells.

    ``events`` is ``(N, 2+K)`` with rows ``[start_norm, width_norm, *one_hot]``.
    Returns ``(n_positions,)`` int labels: 0 is background, ``k + 1`` is class k.
    """
    labels = np.zeros(n_positions, dtype=np.int64)
    for row in np.asarray(events):
        lo = int(round(row[0] * n_positions))
        hi = max(lo + 1, int(round((row[0] + row[1]) * n_positions)))
        labels[lo:hi] = np.argmax(row[2:]) + 1
    return labels


def _labels_to_events(proba: np.ndarray) -> np.ndarray:
    """Turn per-position class probabilities ``(P, 1+K)`` into event boxes.

    Column 0 is background. Each maximal run of positions whose argmax is the
    same class ``k > 0`` becomes one ``[start_norm, width_norm, *scores]`` row,
    where the scores are the run's mean class probabilities.
    """
    n_pos, n_cols = proba.shape
    pred = proba.argmax(axis=1)
    bounds = np.flatnonzero(np.diff(pred)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [n_pos]])
    rows = [
        [s / n_pos, (e - s) / n_pos, *proba[s:e, 1:].mean(axis=0)]
        for s, e in zip(starts, ends)
        if pred[s] != 0
    ]
    return np.asarray(rows, dtype=np.float32).reshape(-1, n_cols + 1)


class _PerPositionEventAdapter(BaseTSFMAdapter):
    """Event detection via per-position features + logistic regression.

    Subclasses map a ``(T, C)`` series to ``(P, D)`` features on a grid of P
    positions (P is model-determined). Event boxes use normalised coordinates,
    so the training boxes are rasterised onto that grid to fit the head, and
    the head's per-position predictions are turned back into boxes.
    """

    # Long recordings (e.g. MITDB) yield millions of positions: subsample.
    max_train_positions = 100_000

    def __init__(self, solver: "BaseTSFMSolver") -> None:
        self.solver = solver

    def _features(self, series: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit(
        self, X_train: Sequence[np.ndarray], y_train: Sequence[np.ndarray]
    ) -> "_PerPositionEventAdapter":
        self._n_classes = np.asarray(y_train[0]).shape[1] - 2
        cap = max(1, self.max_train_positions // len(X_train))
        rng = np.random.default_rng(0)
        feats, labels = [], []
        for series, events in zip(X_train, y_train):
            f = self._features(np.asarray(series, dtype=np.float32))  # (P, D)
            lab = _events_to_labels(events, len(f))  # (P,)
            if len(f) > cap:
                idx = rng.choice(len(f), cap, replace=False)
                f, lab = f[idx], lab[idx]
            feats.append(f)
            labels.append(lab)
        X, y = np.concatenate(feats), np.concatenate(labels)
        self._head = LogisticRegression(max_iter=1000).fit(X, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        # x: (T, C) → events: (N, 2+K) rows [start_norm, width_norm, *scores]
        f = self._features(np.asarray(x, dtype=np.float32))  # (P, D)
        proba = np.zeros((len(f), self._n_classes + 1))
        proba[:, self._head.classes_] = self._head.predict_proba(f)
        return _labels_to_events(proba)


class _TimeEmbedEventAdapter(_PerPositionEventAdapter):
    """Per-position features from the solver's temporal embedding."""

    def _features(self, series: np.ndarray) -> np.ndarray:
        return self.solver.time_embed([series])[0]  # (T', D)


class _WindowedEventAdapter(_PerPositionEventAdapter):
    """Per-timestep features from a causal window embedded at every position.

    Positions near the start of the series are zero-padded so that every
    timestep receives a score.
    """

    def __init__(self, solver: "BaseTSFMSolver", window_size: int) -> None:
        super().__init__(solver)
        self.window_size = window_size

    def _features(self, series: np.ndarray) -> np.ndarray:
        if series.ndim == 1:
            series = series[:, None]
        T, C = series.shape
        padded = np.zeros((self.window_size - 1 + T, C), dtype=np.float32)
        padded[self.window_size - 1 :] = series
        windows = [padded[t : t + self.window_size] for t in range(T)]
        return self.solver.embed(windows)  # (T, D)


class LinearProbeHead:
    """Parameters of the classification head fitted on the embeddings.

    A solver inherits them with ``class Solver(LinearProbeHead,
    BaseTSFMSolver)``, and overrides the ones it changes.
    """

    parameters = {
        "classifier": ["log_reg"],
        "penalty": ["l2"],
        "C": [1.0],
        "alpha": [1.0],
        "n_estimators": [100],
    }


# ---------------------------------------------------------------------------
# Base solver
# ---------------------------------------------------------------------------


class BaseTSFMSolver(BaseSolver):
    """Template solver for Time Series Foundation Models.

    It handles common boilerplate such as:
    - Device management (CUDA vs CPU, dtype selection)
    - Model loading and caching in set_objective (untimed)
    - Adapter setup based on task type
    - Metadata and data storage
    - Forecast batching for multi-series, multi-cutoff predictions

    Subclasses only need to implement:
    - supported_tasks: set of task names the model supports
    - model_id: unique string identifying the current model variant
    - load_model(): load/initialize the model for the given device
    - At least one of forecast_batch / embed_batch / time_embed_batch

    Attributes
    ----------
    supported_tasks
        Subset of TaskType that this solver supports. Must be set by subclass.

    task
        Current task being solved (set in set_objective).

    X_train, y_train : array-like
        Training data (set in set_objective).

    meta
        Task metadata like prediction_length, n_classes, etc.

    model
        The loaded TSFM model, cached by model_id across set_objective calls
        and kept when the same solver runs on another dataset.

    device
        "cuda" or "cpu", automatically selected in set_objective.

    dtype
        The data type of both data and model.
        Default to bfloat16 on CUDA, float32 elsewhere.

    inference_batch_size
        Max number of (series, cutoff) windows sent to the model per
        forward call, 128 unless the subclass declares it as a parameter.
    """

    task: TaskType

    X_train: Sequence[np.ndarray]
    y_train: Sequence[np.ndarray] | None
    meta: dict[str, Any]

    model: Any = None
    _loaded_model_id: str | None = None
    device: str | torch.device
    dtype: str | torch.dtype

    # Single fit/predict pass: pin it so the cache key never depends on the
    # Objective's lazily inherited value.
    sampling_strategy = "run_once"

    # The weights do not depend on the data: benchopt keeps them when the same
    # solver runs on another dataset, and frees them with the solver.
    keep_state = ("model", "_loaded_model_id")

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        # model/_loaded_model_id are deliberately not reset here: they are kept.
        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    @abstractmethod
    def supported_tasks(self) -> set[TaskType]:
        """Return a set of supported task names."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """A unique string identifying the current model variant."""

    @abstractmethod
    def load_model(self, device: str | torch.device, dtype: torch.dtype) -> Any:
        """Load and return the TSFM model.

        Called once per model_id (cached by base class). This method is
        called inside set_objective and is NOT timed.

        Parameters
        ----------
        device
            "cuda" or "cpu"
        dtype
            torch.bfloat16 or torch.float32

        Returns
        -------
        model : object
            The loaded TSFM model
        """

    def build_adapter(self, task: TaskType, model: Any) -> BaseTSFMAdapter:
        """Create and optionally fit a task-specific adapter.

        Default strategies — the first capability the solver implements is used:

        forecasting
            1. forecast_batch  (zero-shot, via _SolverForecastAdapter)
            2. embed_batch     (windowed ridge regression, via _WindowedForecastAdapter)
        classification
            1. embed_batch     (flat embedding + LinearProbeAdapter)
            2. time_embed_batch (mean-pooled temporal embedding + LinearProbeAdapter)
        anomaly_detection
            1. forecast_batch  (forecast-error score, via ForecastResidualAdapter)
            2. embed_batch     (distance-from-mean score, via LinearProbeAdapter)
        event_detection
            1. time_embed_batch (per-position LogReg, via _TimeEmbedEventAdapter)
            2. embed_batch      (causal-windowed LogReg, via _WindowedEventAdapter)

        Override this method if the model requires custom adapter logic.

        # TODO: move this strategy documentation to a "how to add a model" docs
        # page; also add a pointer from AGENTS.md for coding agents.

        Parameters
        ----------
        task
            One of the supported tasks
        model
            The loaded TSFM model

        Returns
        -------
        adapter : BaseTSFMAdapter
            A fitted (or zero-shot) adapter ready for prediction
        """
        pred_len = self.meta.get("prediction_length", 1)
        window_size = getattr(self, "window_size", max(pred_len * 2, 64))

        match task:
            case "forecasting":
                if self.can_forecast:
                    return _SolverForecastAdapter(self)
                if self.can_embed:
                    adapter = _WindowedForecastAdapter(self, window_size, pred_len)
                    adapter.fit(self.X_train)
                    return adapter
                raise NotImplementedError(
                    f"{self.name} must implement forecast_batch or embed_batch "
                    "for task='forecasting'"
                )

            case "classification":
                if self.can_embed:
                    encoder = _SolverEmbedEncoder(self)
                elif self.can_time_embed:
                    encoder = _SolverTimeEmbedPooledEncoder(self)
                else:
                    raise NotImplementedError(
                        f"{self.name} must implement embed_batch or time_embed_batch "
                        "for task='classification'"
                    )
                adapter = LinearProbeAdapter(
                    encoder,
                    task="classification",
                    n_classes=self.meta.get("n_classes"),
                    classifier=getattr(self, "classifier", "log_reg"),
                    penalty=getattr(self, "penalty", "l2"),
                    C=getattr(self, "C", 1.0),
                    alpha=getattr(self, "alpha", 1.0),
                    n_estimators=getattr(self, "n_estimators", 100),
                )
                adapter.fit(self.X_train, self.y_train)
                return adapter

            case "anomaly_detection":
                # Datasets carry point-level labels, so scores must be
                # point-level: the embed fallback broadcasts one score per
                # series, not per timestep.
                if self.can_forecast:
                    return ForecastResidualAdapter(_SolverForecastAdapter(self))
                if self.can_embed:
                    encoder = _SolverEmbedEncoder(self)
                    adapter = LinearProbeAdapter(encoder, task="anomaly_detection")
                    adapter.fit(self.X_train, self.y_train)
                    return adapter
                raise NotImplementedError(
                    f"{self.name} must implement forecast_batch or embed_batch "
                    "for task='anomaly_detection'"
                )

            case "event_detection":
                assert self.y_train is not None, "event_detection needs y_train"
                if self.can_time_embed:
                    adapter = _TimeEmbedEventAdapter(self)
                    adapter.fit(self.X_train, self.y_train)
                    return adapter
                if self.can_embed:
                    adapter = _WindowedEventAdapter(self, window_size)
                    adapter.fit(self.X_train, self.y_train)
                    return adapter
                raise NotImplementedError(
                    f"{self.name} must implement time_embed_batch or embed_batch "
                    "for task='event_detection'"
                )

            case _:
                raise NotImplementedError(f"Unknown task: {task!r}")

    def skip(self) -> str | None:
        """Skip unsupported tasks."""
        task = self.dataset_.task
        reason = None
        if task not in self.supported_tasks:
            reason = f"{self.name} solver does not support task={task!r}"
        return reason

    def set_objective(
        self,
        X_train: Sequence[np.ndarray],
        y_train: Sequence[np.ndarray] | None,
        task: TaskType,
        **meta: Any,
    ) -> None:
        """Initialize solver for a task.

        Automatically handles device selection, dtype choice, and model
        loading/caching. Subclasses can override to add custom logic
        *after* calling super().set_objective(...).

        Parameters
        ----------
        X_train
            Training data
        y_train
            Training labels (may be None for unsupervised tasks)
        task
            Task name
        **meta
            Task metadata (prediction_length, n_classes, etc.)
        """
        self.task = task
        self.X_train = X_train
        self.y_train = y_train
        self.meta = meta

        # bfloat16 is well-supported on CUDA but poorly on CPU/MPS;
        # fall back to float32 elsewhere.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        # Load model, caching by model_id across set_objective calls.
        current_id = self.model_id
        if self._loaded_model_id != current_id:
            self.model = self.load_model(self.device, self.dtype)
            self._loaded_model_id = current_id

    def run(self, _: Any) -> None:
        """Build and fit task-specific adapter."""
        self._adapter = self.build_adapter(self.task, self.model)

    def get_result(self) -> dict[str, Any]:
        """Return the fitted adapter."""
        return {"model": self._adapter}

    @property
    def can_forecast(self) -> bool:
        # A model is supposed to have forecast capabilities iff
        # it overrides the `forecast_batch` method
        return type(self).forecast_batch is not BaseTSFMSolver.forecast_batch

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        """The quantile levels to use for forecasting.

        Must be overridden by subclasses that support forecasting. Implement
        this to expose the model's native quantile levels
        (e.g. ``tuple(pipeline.quantiles)``). If looking this up is
        expensive (e.g. it requires the loaded model), override as a
        ``functools.cached_property`` instead.
        """
        raise NotImplementedError(
            f"{self.name} must implement quantile_levels to support forecasting"
        )

    def forecast_batch(
        self,
        inputs: list[torch.Tensor],
        covariates: Sequence[Covariates],
        prediction_length: int,
    ) -> list[torch.Tensor]:
        """Forecast on a batch of prepared inputs.

        Parameters
        ----------
        inputs
            Prepared input tensors of shape: (lookback, channel)
        covariates
            Corresponding covariates for each input
        prediction_length
            Number of future steps to forecast

        Returns
        -------
        list of torch.Tensor
            Model output tensors of shape: (horizon, channel, quantiles)
        """
        raise NotImplementedError(
            "Subclasses must implement forecast_batch to call their model"
        )

    def forecast(
        self,
        x: ForecastInput,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> ForecastOutput:
        """Generic per-series, per-cutoff forecast batching.

        Handles input preparation, batching, and output reconstruction.
        Calls forecast_batch() for actual model inference.

        Parameters
        ----------
        x
            Input with series list and per-series cutoff indexes
        prediction_length
            Forecast horizon
        quantile_levels
            Quantile levels in outputs

        Returns
        -------
        ForecastOutput
            With per-series quantile arrays
        """
        inputs = []
        covariates = []
        layout = []  # (series_idx, cutoff_idx) per input
        per_series_shape = []  # (C, n_cutoffs) per series

        for series_idx, (series, cutoffs) in enumerate(zip(x.x, x.cutoff_indexes)):
            series = np.asarray(series, dtype=np.float32)
            if series.ndim == 1:
                series = series[:, None]
            _, C = series.shape
            per_series_shape.append((C, len(cutoffs)))

            for cutoff_idx, cutoff in enumerate(cutoffs):
                hist = series[:cutoff]  # (T_cutoff, C)
                inputs.append(torch.from_numpy(hist))
                covariates.append(
                    x.covariates.slice(series_idx, cutoff, prediction_length)
                )
                layout.append((series_idx, cutoff_idx))

        if not inputs:
            return ForecastOutput(quantiles=[], quantile_levels=quantile_levels)

        # Run in batches so very large datasets do not go through the model
        # as a single oversized batch.
        batch_size = getattr(self, "inference_batch_size", 128)
        if getattr(self, "cross_learning", False):
            # One window per series per batch: a later window's history
            # holds an earlier one's target.
            groups = windows_by_distance_to_end(x.x, x.cutoff_indexes)
        else:
            groups = [np.arange(len(inputs))]
        raw = {}
        for group in groups:
            for start in range(0, len(group), batch_size):
                idx = group[start : start + batch_size]
                preds = self.forecast_batch(
                    [inputs[i] for i in idx],
                    [covariates[i] for i in idx],
                    prediction_length,
                )
                raw.update(zip(idx, preds))

        per_series_preds = [[None] * n_cutoffs for _, n_cutoffs in per_series_shape]
        for i, (series_idx, cutoff_idx) in enumerate(layout):
            per_series_preds[series_idx][cutoff_idx] = raw[i].float().cpu().numpy()

        per_series = [np.stack(preds) for preds in per_series_preds]

        return ForecastOutput(quantiles=per_series, quantile_levels=quantile_levels)

    @property
    def can_embed(self) -> bool:
        # A model is supposed to have static embed capabilities iff
        # it overrides the `embed_batch` method
        return type(self).embed_batch is not BaseTSFMSolver.embed_batch

    def embed_batch(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Compute static embeddings on a batch of series.

        Parameters
        ----------
        inputs : list of torch.Tensor, shape (T, C)
            One tensor per series (full series, not windowed).

        Returns
        -------
        list of torch.Tensor, shape (D,)
            One flat embedding vector per input series.
        """
        raise NotImplementedError(
            "Subclasses must implement embed_batch to call their model"
        )

    def embed(self, x: list[np.ndarray]) -> np.ndarray:
        """Compute static embeddings for a list of series.

        Calls embed_batch() and stacks results into a 2-D array.

        Parameters
        ----------
        x : list of np.ndarray, shape (T_i, C)
            Input series (variable length).

        Returns
        -------
        np.ndarray, shape (N, D)
            One flat embedding per input series.
        """
        inputs = []
        for series in x:
            arr = np.asarray(series, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]  # (T,) → (T, 1)
            inputs.append(torch.from_numpy(arr))
        results = self.embed_batch(inputs)
        return np.stack([r.float().cpu().numpy() for r in results], axis=0)

    @property
    def can_time_embed(self) -> bool:
        # A model is supposed to have temporal embed capabilities iff
        # it overrides the `time_embed_batch` method
        return type(self).time_embed_batch is not BaseTSFMSolver.time_embed_batch

    def time_embed_batch(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Compute temporal embeddings on a batch of series.

        Parameters
        ----------
        inputs : list of torch.Tensor, shape (T, C)
            One tensor per series (full series, not windowed).

        Returns
        -------
        list of torch.Tensor, shape (T', D)
            One temporal embedding per input series; T' is model-determined
            (depends on stride and windowing).
        """
        raise NotImplementedError(
            "Subclasses must implement time_embed_batch to call their model"
        )

    def time_embed(self, x: list[np.ndarray]) -> list[np.ndarray]:
        """Compute temporal embeddings for a list of series.

        Calls time_embed_batch() and converts results to numpy.

        Parameters
        ----------
        x : list of np.ndarray, shape (T_i, C)
            Input series (variable length).

        Returns
        -------
        list of np.ndarray, shape (T'_i, D)
            Temporal embeddings; T'_i is model-determined per series.
        """
        inputs = []
        for series in x:
            arr = np.asarray(series, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]  # (T,) → (T, 1)
            inputs.append(torch.from_numpy(arr))
        results = self.time_embed_batch(inputs)
        return [r.float().cpu().numpy() for r in results]
