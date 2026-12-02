"""Moment solver for the TSFM benchmark.

Directly supports:
  - forecasting : zero-shot point forecast via ``MOMENTPipeline.forecast``

Additionally provides:
  - ``time_embed_batch``: per-patch embeddings, for event detection via the
    default adaptation strategies.
  - ``embed_batch``: the same embeddings pooled over time, for
    classification via the default adaptation strategies.

Model loading is done in ``set_objective`` (untimed).

References:
    https://huggingface.co/AutonLab/MOMENT-1-large
"""

import numpy as np
import torch
from momentfm import MOMENTPipeline

from benchmark_utils.adapters import POOLERS
from benchmark_utils.base_solver import BaseTSFMSolver


class Solver(BaseTSFMSolver):
    """Moment foundation model solver.

    Supports forecasting (zero-shot), classification (linear probe) and
    event detection (per-patch linear probe).
    """

    name = "Moment"

    requirements = [
        "pip::momentfm @ git+https://github.com/moment-timeseries-foundation-model/moment.git",
    ]

    sampling_strategy = "run_once"

    # Number of 512-step windows per forward pass in time_embed_batch.
    EMBED_BATCH_SIZE = 32

    parameters = {
        "checkpoint": ["AutonLab/MOMENT-1-large"],
        "pooler": ["mean"],
        "classifier": ["log_reg"],
        "penalty": ["l2"],
        "C": [1.0],
        "alpha": [1.0],
        "n_estimators": [100],
    }

    test_config = {
        "checkpoint": "AutonLab/MOMENT-1-small",
    }

    @property
    def supported_tasks(self):
        return {"forecasting", "classification", "event_detection"}

    @property
    def model_id(self):
        return self.checkpoint

    def load_model(self, device, dtype):
        pipeline = MOMENTPipeline.from_pretrained(
            self.checkpoint,
            torch_dtype=torch.float32,
        )
        return pipeline.to(device)

    @property
    def quantile_levels(self):
        return (0.5,)  # Moment outputs point forecasts only

    def forecast_batch(self, inputs, covariates, prediction_length):
        device = next(self.model.parameters()).device
        # MOMENT-1 pretrains on fixed 512-step windows (64 patches) and
        # claims no longer context, so the lookback is capped at the
        # training horizon. This also keeps inputs clear of momentfm's
        # fixed 5000-patch positional buffer, whose overflow crashes
        # the encoder.
        max_context = 64 * self.model.patch_len
        results = []
        for inp in inputs:
            # inp: (T, C) — Moment expects (1, C, T)
            if inp.shape[0] > max_context:
                inp = inp[-max_context:]
            x_enc = inp.float().T.unsqueeze(0).to(device)  # (1, C, T)
            input_mask = torch.ones(1, inp.shape[0], dtype=torch.float32, device=device)

            with torch.no_grad():
                outputs = self.model.forecast(
                    x_enc=x_enc,
                    input_mask=input_mask,
                    prediction_length=prediction_length,
                )

            forecast = outputs.forecast if hasattr(outputs, "forecast") else outputs
            if isinstance(forecast, tuple):
                forecast = forecast[0]

            arr = forecast.squeeze(0).float().cpu()  # (C, H) or (H,)
            if arr.ndim == 1:
                arr = arr.unsqueeze(-1)  # (H, 1)
            elif arr.shape[0] != prediction_length:
                arr = arr.T  # (H, C)
            arr = arr[:prediction_length]

            results.append(arr.unsqueeze(-1))  # (H, C, 1)
        return results

    def embed_batch(self, inputs):
        pooler = POOLERS[self.pooler]()
        results = []
        for inp, emb in zip(inputs, self.time_embed_batch(inputs)):
            # (T', C*D) → (1, T', C, D) to match pooler convention
            emb_4d = emb.reshape(1, emb.shape[0], inp.shape[1], -1).numpy()
            pooled = pooler.pool(emb_4d)  # (1, C, D)
            results.append(torch.from_numpy(pooled[0].reshape(-1).astype(np.float32)))
        return results

    def time_embed_batch(self, inputs):
        # MOMENT-1 is pretrained on 512-step windows (64 patches), so each
        # series is left-padded (masked out) to a multiple of 512 and cut
        # into windows that are embedded independently. Fully padded patches
        # are dropped again, giving one embedding per patch of the series.
        device = next(self.model.parameters()).device
        patch_len = self.model.patch_len
        context = 64 * patch_len
        results = []
        for inp in inputs:
            T, C = inp.shape
            pad = (-T) % context
            x = torch.nn.functional.pad(inp.float().T, (pad, 0))  # (C, pad + T)
            windows = x.reshape(C, -1, context).transpose(0, 1).contiguous()
            mask = torch.ones(windows.shape[0], context)  # (W, context)
            mask[0, :pad] = 0.0
            embs = []
            for i in range(0, len(windows), self.EMBED_BATCH_SIZE):
                with torch.no_grad():
                    outputs = self.model.embed(
                        x_enc=windows[i : i + self.EMBED_BATCH_SIZE].to(device),
                        input_mask=mask[i : i + self.EMBED_BATCH_SIZE].to(device),
                        reduction="none",
                    )
                embs.append(outputs.embeddings.float().cpu())  # (B, C, 64, D)
            # (W, C, 64, D) → (W * 64, C * D), then drop the padded patches
            emb = torch.cat(embs).permute(0, 2, 1, 3).reshape(-1, C * embs[0].shape[-1])
            results.append(emb[pad // patch_len :])
        return results
