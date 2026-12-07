"""TimEE solver for time series classification.

TimEE is a time-series foundation model for in-context classification that
processes training and test series in a single forward pass without gradient
updates.

References:
    https://arxiv.org/abs/2607.07500
    https://github.com/automl/timee
    https://huggingface.co/liamsbhoo/timee
"""

import warnings

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from timee import TimeeClassifier, TimeeMultivariateClassifier

from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.base_solver import BaseTSFMSolver


def _to_timee_array(X):
    """Convert ``[(T_i, C)]`` (or ``[(T_i,)]``) series to ``(N, C, T)`` float32."""
    series = [
        np.asarray(s, dtype=np.float32)[:, None]
        if np.ndim(s) == 1
        else np.asarray(s, dtype=np.float32)
        for s in X
    ]
    max_len = max(s.shape[0] for s in series)
    out = np.full((len(series), series[0].shape[1], max_len), np.nan, dtype=np.float32)
    for i, s in enumerate(series):
        out[i, :, max_len - s.shape[0] :] = s.T
    return out


def _gpu_refused(error):
    """A CUDA out-of-memory or launch-grid error, or TimEE giving up on one."""
    return isinstance(error, torch.OutOfMemoryError) or any(
        m in str(error) for m in ("invalid configuration", "GPU OOM")
    )


class _TimeeAdapter(BaseTSFMAdapter):
    """In-context classification adapter wrapping a TimEE classifier."""

    def __init__(self, model, X_train, y_train):
        self.model = model
        self.X_train = list(X_train)
        self.y_train = np.asarray(y_train)

    def _context(self, size):
        """``size`` training windows, with the class proportions, fixed draw."""
        keep = np.arange(len(self.y_train))
        if size < len(keep):
            keep, _ = train_test_split(
                keep, train_size=size, stratify=self.y_train, random_state=0
            )
        return _to_timee_array([self.X_train[i] for i in keep]), self.y_train[keep]

    MAX_CONTEXT = 8192  # training windows; larger contexts run out of GPU memory

    def predict(self, x):
        # When the GPU refuses even a single test window, the context is halved
        # and the prediction starts over.
        size = min(len(self.y_train), self.MAX_CONTEXT)
        while True:
            X_train, y_train = self._context(size)
            try:
                return self._predict_chunks(X_train, y_train, _to_timee_array(x))
            except RuntimeError as e:
                if not _gpu_refused(e) or size <= 2 * len(np.unique(self.y_train)):
                    raise
                torch.cuda.empty_cache()
                size //= 2
                warnings.warn(f"TimEE context reduced to {size} training windows")

    def _predict_chunks(self, X_train, y_train, X_test):
        # Without ensemble transforms, train and test are concatenated along N.
        if not getattr(self.model, "transforms", True):
            target = max(X_train.shape[-1], X_test.shape[-1])
            if X_train.shape[-1] < target:
                pad = target - X_train.shape[-1]
                X_train = np.pad(
                    X_train, ((0, 0), (0, 0), (pad, 0)), constant_values=np.nan
                )
            if X_test.shape[-1] < target:
                pad = target - X_test.shape[-1]
                X_test = np.pad(
                    X_test, ((0, 0), (0, 0), (pad, 0)), constant_values=np.nan
                )
        # All test windows at once, halved when the GPU refuses: a large batch of
        # long multichannel windows exceeds the CUDA launch grid, an error that
        # TimEE's own out-of-memory retry does not catch.
        preds, chunks = {}, [(0, len(X_test))]
        while chunks:
            start, stop = chunks.pop()
            try:
                preds[start] = self.model.predict(X_train, y_train, X_test[start:stop])[
                    0
                ]
            except RuntimeError as e:
                if not _gpu_refused(e) or stop - start == 1:
                    raise
                torch.cuda.empty_cache()
                mid = (start + stop) // 2
                chunks += [(start, mid), (mid, stop)]
        return np.concatenate([np.asarray(preds[k]) for k in sorted(preds)])


class Solver(BaseTSFMSolver):
    """TimEE in-context learning solver."""

    name = "TimEE"
    requirements = ["pip::timee-ts>=0.1.1"]
    supported_tasks = {"classification"}
    parameters = {"checkpoint": ["liamsbhoo/timee"], "use_ensemble": [True]}

    @property
    def model_id(self):
        return f"{self.checkpoint}:ensemble={self.use_ensemble}"

    def load_model(self, device, dtype):
        cls = (
            TimeeMultivariateClassifier
            if "multivariate" in self.checkpoint
            else TimeeClassifier
        )
        return cls.from_pretrained(
            self.checkpoint, device=device, use_ensemble=self.use_ensemble
        )

    def build_adapter(self, task, model):
        if task == "classification":
            return _TimeeAdapter(model, self.X_train, self.y_train)
        return super().build_adapter(task, model)
