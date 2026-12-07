"""Moment solver for the TSFM benchmark.

Directly supports:
  - forecasting : zero-shot point forecast via ``MOMENTPipeline.forecast``

Additionally provides:
  - ``time_embed_batch``: per-patch embeddings, which the base solver
    mean-pools for classification and probes per patch for event detection.

Model loading is done in ``set_objective`` (untimed).

References:
    https://huggingface.co/AutonLab/MOMENT-1-large
"""

import torch
from einops import rearrange
from momentfm import MOMENTPipeline

from benchmark_utils.base_solver import (
    BaseTSFMSolver,
    LinearProbeHead,
    embed_in_batches,
)


class Solver(LinearProbeHead, BaseTSFMSolver):
    """Moment foundation model solver.

    Supports forecasting (zero-shot), classification (linear probe) and
    event detection (per-patch linear probe).
    """

    name = "Moment"

    requirements = [
        "pip::momentfm @ git+https://github.com/moment-timeseries-foundation-model/moment.git",
        "pip::einops",
    ]

    sampling_strategy = "run_once"

    # 512-step windows per forward pass in time_embed_batch.
    EMBED_BATCH_SIZE = 32

    parameters = {
        "checkpoint": ["AutonLab/MOMENT-1-large"],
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

    def time_embed_batch(self, inputs):
        """One (patches, C * D) array per (T, C) input."""
        # MOMENT-1 reads 512-step windows: series are left-padded to a multiple
        # of 512 and the padded patches dropped. A partly missing patch is
        # masked, so the first patch is completed with the first value.
        device = next(self.model.parameters()).device
        patch_len = self.model.patch_len
        context = 64 * patch_len
        windows, counts, pads = [], [], []
        for inp in inputs:
            pad = (-inp.shape[0]) % context
            x = inp.float().T
            x = torch.cat([x[:, :1].expand(-1, pad % patch_len), x], dim=1)
            x = torch.nn.functional.pad(x, (pad - pad % patch_len, 0), value=torch.nan)
            series_windows = x.reshape(len(x), -1, context).permute(1, 2, 0)
            windows.extend(series_windows)  # (context, C) each
            counts.append(len(series_windows))
            pads.append(pad)

        def embed(x):  # (B, context, C) -> B windows of (64, C * D)
            mask = torch.isfinite(x).all(dim=-1).float()  # padding and gaps
            with torch.no_grad():
                out = self.model.embed(
                    x_enc=torch.nan_to_num(x).transpose(1, 2).to(device),
                    input_mask=mask.to(device),
                    reduction="none",
                )
            return rearrange(out.embeddings.float().cpu(), "b c p d -> b p (c d)")

        embs = embed_in_batches(windows, embed, self.EMBED_BATCH_SIZE)
        results, start = [], 0
        for n, pad in zip(counts, pads):
            results.append(torch.cat(embs[start : start + n])[pad // patch_len :])
            embs[start : start + n] = [None] * n  # frees the windows as we go
            start += n
        return results
