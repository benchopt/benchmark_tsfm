"""EEGNet, a compact EEG network trained from scratch for classification.

The baseline for the EEG foundation models: braindecode's EEGNet, trained
with Adam on the training windows, each standardized per channel. Other
series run on stand-in electrodes (see :mod:`benchmark_utils.eeg`).

References:
    https://arxiv.org/abs/1611.08024
    https://braindecode.org/
"""

import numpy as np
import torch
from benchopt import BaseSolver
from braindecode.models import EEGNet

from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.base_solver import to_length
from benchmark_utils.eeg import to_model_rate


def _to_tensor(X, device, meta, length):
    """(N, T, C) windows to an (N, C, T) tensor, standardized per channel."""
    x = np.stack([to_length(w, length) for w in X]).transpose(0, 2, 1)
    x = to_model_rate(x, meta, meta.get("sfreq"))
    x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    x = (x - x.mean(dim=2, keepdim=True)) / x.std(dim=2, keepdim=True).clamp_min(1e-6)
    return x.to(device)


class _EEGNetClassifier(BaseTSFMAdapter):
    """Predict the class of each window with a trained EEGNet."""

    def __init__(self, network, device, batch_size, meta, length):
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self.meta = meta
        self.length = length

    def predict(self, x):
        X = _to_tensor(x, self.device, self.meta, self.length)
        self.network.eval()
        with torch.no_grad():
            logits = [
                self.network(X[i : i + self.batch_size])
                for i in range(0, len(X), self.batch_size)
            ]
        return torch.cat(logits).argmax(dim=1).cpu().numpy()


class Solver(BaseSolver):
    """EEGNet trained from scratch."""

    name = "EEGNet"

    requirements = ["pip::braindecode"]

    sampling_strategy = "run_once"

    parameters = {
        "n_epochs": [50],
        "batch_size": [32],
        "lr": [1e-3],
    }

    def skip(self):
        reason = None
        if self.dataset_.task != "classification":
            reason = f"{self.name} does not support task={self.dataset_.task!r}"
        return reason

    def set_objective(self, X_train, y_train, task, **meta):
        self.X_train = X_train
        self.y_train = y_train
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.meta = meta
        # EEGNet takes one input length: the longest training series.
        self.length = max(len(x) for x in X_train)
        n_chans, n_times = _to_tensor(X_train[:1], "cpu", meta, self.length).shape[1:]
        self.network = EEGNet(
            n_chans=n_chans, n_outputs=meta["n_classes"], n_times=n_times
        ).to(self.device)

    def run(self, _):
        X = _to_tensor(self.X_train, self.device, self.meta, self.length)
        y = torch.as_tensor(np.asarray(self.y_train), device=self.device)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X, y),
            batch_size=self.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr)
        self.network.train()
        for _ in range(self.n_epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.network(xb), yb)
                loss.backward()
                optimizer.step()

    def get_result(self):
        return {
            "model": _EEGNetClassifier(
                self.network, self.device, self.batch_size, self.meta, self.length
            )
        }
