"""REVE, an EEG foundation model, as a frozen encoder for classification.

REVE embeds each patch of each channel with the 3D position of its electrode,
so it takes any montage of monopolar 10-20 electrodes, named by the EEG
datasets' ``ch_names``. Bipolar derivations have no single position, so
those datasets are skipped. Windows are resampled to 200 Hz, the rate of its
pretraining, and divided by 100, the default scaling of REVE's downstream
evaluation (its pretraining z-scores whole recordings, so there is no unit to
match). Other series run on stand-in electrodes (see
:mod:`benchmark_utils.eeg`). Their tokens are pooled into one embedding as
set by ``pooler``, and a linear probe classifies it.

References:
    https://huggingface.co/brain-bzh/reve-base
    https://arxiv.org/abs/2510.21585
    https://github.com/braindecode/OpenEEGBench
"""

import numpy as np
import torch
from braindecode.models import REVE

from benchmark_utils.adapters import POOLERS
from benchmark_utils.base_solver import BaseTSFMSolver, embed_in_batches, to_length
from benchmark_utils.eeg import channel_names, to_model_rate

REVE_SFREQ = 200
UV_SCALE = 100.0


class Solver(BaseTSFMSolver):
    """REVE frozen encoder with a linear probe.

    Parameters
    ----------
    checkpoint : str
        Hugging Face repository of the pretrained weights.
    pooler : {"flatten", "mean", "max", "last"}
        "flatten" keeps every token (C * P * D features), the REVE paper's
        linear probing without pooling. "mean", "max" and "last" pool the
        tokens of each channel over time with the shared ``POOLERS`` (C * D),
        as the other foundation models.
    batch_size : int
        Number of windows per forward pass.
    """

    name = "REVE"

    requirements = ["pip::braindecode[hub]"]

    parameters = {
        "checkpoint": ["brain-bzh/reve-base"],
        "pooler": ["flatten"],
        "batch_size": [64],
    }

    @property
    def supported_tasks(self):
        return {"classification"}

    def skip(self):
        reason = super().skip()
        meta = getattr(self.dataset_, "meta", {})
        if reason is None and meta.get("bipolar"):
            reason = f"{self.name} needs monopolar electrodes"
        return reason

    @property
    def model_id(self):
        names = channel_names(self.meta, np.asarray(self.X_train[0]).shape[1])
        return (self.checkpoint, tuple(names), len(self.X_train[0]))

    def load_model(self, device, dtype):
        window = np.asarray(self.X_train[0]).T
        names = channel_names(self.meta, window.shape[0])
        model = REVE.from_pretrained(
            self.checkpoint,
            n_outputs=self.meta["n_classes"],
            n_chans=len(names),
            n_times=to_model_rate(window, self.meta, REVE_SFREQ).shape[-1],
            sfreq=REVE_SFREQ,
            chs_info=[{"ch_name": name} for name in names],
        )
        return model.to(device).eval()

    def embed_batch(self, inputs):
        pooler = None if self.pooler == "flatten" else POOLERS[self.pooler]()
        if pooler is None:
            # Flattened tokens grow with the length: one length per dataset.
            length = max(len(x) for x in self.X_train)
            inputs = [torch.from_numpy(to_length(x.numpy(), length)) for x in inputs]

        def embed(x):  # (B, T, C) -> B vectors
            x = to_model_rate(
                x.float().numpy().transpose(0, 2, 1), self.meta, REVE_SFREQ
            )
            x = torch.from_numpy(np.ascontiguousarray(x)).float().to(self.device)
            x = x / UV_SCALE
            with torch.no_grad():
                tokens = self.model(x, return_features=True)["features"]  # (B, C, P, D)
            tokens = tokens.cpu().numpy()
            if pooler is not None:
                # (B, C, P, D) -> (B, P, C, D), the poolers' convention -> (B, C, D)
                tokens = pooler.pool(tokens.transpose(0, 2, 1, 3))
            return torch.from_numpy(tokens.reshape(len(tokens), -1))

        return embed_in_batches(inputs, embed, self.batch_size)
