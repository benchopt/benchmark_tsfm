"""TimesFM 2.5 and 3.0 zero-shot forecasting.

Weights are loaded in set_objective (untimed); no training is performed.
``version`` selects the model class and its Hugging Face checkpoint.
Covariates are not used. Both versions also classify: ``time_embed_batch``
gives the transformer output over the context patches of each channel, which
the base solver mean-pools into a linear probe. Detection is unsupported.
Histories that are empty or contain infinite values are rejected.

TimesFM 2.5 forecasts each channel independently with the GIFT-Eval
inference profile. Leading missing values are dropped before a channel is
truncated to context_length; TimesFM pads it and interpolates the remaining
gaps, and all-missing channels are rejected. Each forecast_batch call sizes
the model buffer to its longest history, so batch composition can slightly
affect forecasts. The continuous quantile head supports horizons up to 1024;
use_continuous_quantile_head=False selects autoregressive quantiles for
longer horizons. Lookback plus horizon, rounded up to 128, must not exceed
16384: TimesFM raises otherwise.

TimesFM 3.0 runs through upstream's TimesFM3Evaluator with its benchmark
defaults: flip-symmetric averaging, non-negative clamping of non-negative
histories and sorted quantiles. Upstream also pads histories, trims leading
missing values and interpolates the rest. With univariate=False the channels
of a series are forecast jointly with variate attention, in chunks of at most
32; univariate=True forecasts each channel independently. Context is limited
to 15360 steps, and single-pass decoding has no fixed horizon limit.

Older checkpoints (TimesFM 1.0 / 2.0) need ``timesfm<2``, which requires
Python < 3.12 and cannot be installed next to this package: unsupported.

Reference: https://github.com/google-research/timesfm
"""

import math

import numpy as np
import torch
from einops import rearrange
from timesfm import ForecastConfig, TimesFM_2p5_200M_torch
from timesfm3 import TimesFM3Evaluator

from benchmark_utils.base_solver import BaseTSFMSolver, embed_in_batches
from benchmark_utils.forecasting_constants import CANONICAL_QUANTILE_LEVELS


class Solver(BaseTSFMSolver):
    name = "TimesFM"
    requirements = ["pip::timesfm[torch]>=3", "pip::einops"]

    parameters = {
        "version": ["2.5", "3.0"],
        "revision": [None],
        "context_length": [15360],
        "batch_size": [16],
        "use_continuous_quantile_head": [True],  # TimesFM 2.5 only
        "univariate": [False],  # TimesFM 3.0 only
    }

    test_config = {"context_length": 64, "batch_size": 1}

    @property
    def supported_tasks(self):
        return {"forecasting", "classification"}

    @property
    def model_id(self):
        return f"TimesFM-{self.version}@{self.revision}"

    @property
    def quantile_levels(self):
        return CANONICAL_QUANTILE_LEVELS

    def load_model(self, device, dtype):
        # TimesFM runs in float32 regardless of the requested dtype.
        match self.version:
            case "2.5":
                # TimesFM 2.5 picks cuda:0 or CPU itself.
                model = TimesFM_2p5_200M_torch.from_pretrained(
                    "google/timesfm-2.5-200m-pytorch",
                    revision=self.revision,
                    torch_compile=False,
                )
                # Inference runs on one device; otherwise TimesFM pads every
                # batch to batch_size * torch.cuda.device_count() inputs.
                model.model.device_count = 1
                return model
            case "3.0":
                return TimesFM3Evaluator.from_pretrained(
                    "google/timesfm-3.0-pytorch",
                    device=device,
                    revision=self.revision,
                    per_core_batch_size=self.batch_size,
                )
            case _:
                raise ValueError(f"Unsupported TimesFM version {self.version!r}")

    def time_embed_batch(self, inputs):
        """One (patches, C * D) array per (T, C) input."""
        # The transformer output is caught during a one-patch decode, whose
        # first forward pass covers the context patches.
        model = self.model.model
        device = next(model.parameters()).device
        v3 = self.version == "3.0"
        layer = model.transformer_stack if v3 else model.stacked_xf[-1]
        captured = {}
        # Keeps the first call; returns None so the layer output is unchanged.
        handle = layer.register_forward_hook(
            lambda _, __, out: None if "h" in captured else captured.update(h=out[0])
        )

        def embed(x):  # (B, T, C) -> B windows of (patches, C * D)
            target = rearrange(x[:, -self.context_length :], "b t c -> (b c) t")
            target = target.float()
            captured.clear()
            with torch.inference_mode():
                if v3:  # h: (b, v, patches, D)
                    model.decode(target[:, None].to(device), model.output_patch_len)
                    n_context = math.ceil(target.shape[-1] / model.input_patch_len)
                    h = captured["h"][:, 0, :n_context]
                else:  # left-padded and masked to whole 32-step patches
                    pad = -target.shape[-1] % model.p
                    masks = torch.arange(target.shape[-1] + pad) < pad
                    target = torch.nn.functional.pad(target, (pad, 0))
                    masks = masks.expand_as(target)
                    model.decode(model.o, target.to(device), masks.to(device))
                    h = captured["h"]
            return rearrange(h.float().cpu(), "(b c) t d -> b t (c d)", b=len(x))

        try:
            return embed_in_batches(inputs, embed, self.batch_size)
        finally:
            handle.remove()

    def forecast_batch(self, inputs, covariates, prediction_length):
        """Return one (horizon, channels, 9 quantiles) tensor per input history."""
        histories = [inp.numpy() for inp in inputs]
        for x in histories:
            if not x.size or np.isinf(x).any():
                raise ValueError("TimesFM history is empty or contains Inf")
        if not histories:
            return []

        match self.version:
            case "2.5":
                quantiles = self._forecast_2p5(histories, prediction_length)
            case "3.0":
                quantiles = self._forecast_3p0(histories, prediction_length)
            case _:
                raise ValueError(f"Unsupported TimesFM version {self.version!r}")
        if not all(np.isfinite(q).all() for q in quantiles):
            raise ValueError("TimesFM produced non-finite quantile forecasts")
        return [torch.from_numpy(q.transpose(1, 0, 2).copy()) for q in quantiles]

    def _forecast_2p5(self, histories, horizon):
        """Forecast flattened channels; return one (C, H, Q) array per history."""
        channels = []
        for x in histories:
            for col in x.T:
                col = col[np.argmax(~np.isnan(col)) :][-self.context_length :]
                if np.isnan(col).all():
                    raise ValueError("TimesFM history has an all-missing channel")
                channels.append(col)

        # TimesFM rounds max_context up to 32 and max_horizon up to 128.
        self.model.compile(
            ForecastConfig(
                max_context=max(len(c) for c in channels),
                max_horizon=horizon,
                per_core_batch_size=self.batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=self.use_continuous_quantile_head,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        _, quantiles = self.model.forecast(horizon=horizon, inputs=channels)
        # Component 0 is the mean; components 1 through 9 are q0.1 to q0.9.
        quantiles = np.asarray(quantiles)[..., 1:]
        return np.split(quantiles, np.cumsum([x.shape[1] for x in histories])[:-1])

    def _forecast_3p0(self, histories, horizon):
        """Forecast (C, T) contexts; return one (C, H, Q) array per history."""
        contexts = [x[-self.context_length :].T for x in histories]
        # Upstream batches only contexts with equal channel counts.
        groups = {}
        for i, ctx in enumerate(contexts):
            groups.setdefault(0 if self.univariate else len(ctx), []).append(i)
        quantiles = [None] * len(contexts)
        for idx in groups.values():
            outputs = self.model.predict_batch(
                [contexts[i] for i in idx], horizon, univariate=self.univariate
            )
            for i, out in zip(idx, outputs):
                quantiles[i] = out.quantiles
        return quantiles
