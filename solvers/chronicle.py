"""Chronicle zero-shot forecasting and frozen-embedding classification.

Chronicle is a decoder-only transformer trained from scratch on text tokens
and 32-step time series patches in one stream. Weights are loaded in
set_objective (untimed); no training of the backbone is performed, and
covariates and text are not used: a series is given as the begin-of-sequence
token followed by its patches.

``stage`` selects the checkpoint: ``1`` is the pretrained backbone, ``2`` adds
the alignment of the two modalities. The model code is the reference
implementation shipped with the weights, loaded from a pinned revision. Its
``forecast()`` and ``embed()`` helpers are not released yet, so both tasks are
built here on its forward pass, which leaves a reserved input channel at zero.

Forecasting: channels are forecast independently. The model predicts 21
quantiles (0.05 to 0.95) of the next patch; longer horizons append the
median and predict again. Missing values are masked, not imputed.

Classification: ``time_embed_batch`` gives the last hidden states over the
patches of each channel, which the base solver mean-pools into a linear probe,
as in the paper.

Reference: https://github.com/InertialAI/Chronicle
"""

import importlib.util
import json

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from benchmark_utils.base_solver import (
    BaseTSFMSolver,
    LinearProbeHead,
    embed_in_batches,
)

REPO = "InertialAI/Chronicle"
REVISION = "9cc39bfdd21329aa16e308e3e957b532b0a89193"
QUANTILE_LEVELS = tuple(round(0.05 + 0.045 * i, 3) for i in range(21))


def fetch(filename):
    return hf_hub_download(REPO, filename, revision=REVISION)


class Solver(LinearProbeHead, BaseTSFMSolver):
    name = "Chronicle"
    requirements = ["pip::safetensors", "pip::huggingface-hub"]

    parameters = {
        "stage": [1, 2],
        "context_length": [2048],
    }

    batch_size = 64  # channel sequences per forward pass

    @property
    def supported_tasks(self):
        return {"forecasting", "classification"}

    @property
    def model_id(self):
        return f"{REPO}-stage-{self.stage}"

    @property
    def quantile_levels(self):
        return QUANTILE_LEVELS

    def load_model(self, device, dtype):
        # model.py is a single file that only needs torch: it is imported under
        # its own name, not the ``model`` it would take on sys.path.
        spec = importlib.util.spec_from_file_location(
            "chronicle_model", fetch("model.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with open(fetch(f"stage-{self.stage}/config.json")) as f:
            model = module.Chronicle(module.ChronicleConfig(**json.load(f)))
        state = load_file(fetch(f"stage-{self.stage}/model.safetensors"))
        model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
        # Runs in float32 regardless of the requested dtype; the rotary cache
        # is not part of the weights and is built in bfloat16.
        model = model.float().eval()
        model.cos, model.sin = model.cos.float(), model.sin.float()

        # The special tokens follow the vocabulary and have no bytes; the
        # first of them is the begin-of-sequence token.
        token_bytes = torch.load(fetch("tokenizer/token_bytes.pt"), weights_only=True)
        # Kept on the model, which benchopt carries from one dataset to the next.
        model.bos = int((token_bytes == 0).nonzero()[0])
        return model.to(device)

    def _patches(self, x):
        """(B, T) series to (B, N, P) values and validity masks, left-padded."""
        x = x[:, -self.context_length :]
        pad = -x.shape[1] % self.model.config.patch_len
        x = torch.nn.functional.pad(x, (pad, 0), value=torch.nan)
        mask = torch.isfinite(x)
        if not mask.any(dim=1).all():
            raise ValueError("Chronicle input has a channel without any value")
        x = torch.where(mask, x, 0.0).unflatten(1, (-1, self.model.config.patch_len))
        return x, mask.float().unflatten(1, (-1, self.model.config.patch_len))

    def _forward(self, values, mask):
        device = next(self.model.parameters()).device
        bos = torch.full((len(values), 1), self.model.bos, device=device)
        with torch.inference_mode():
            return self.model(
                bos, ts_patches=values.to(device), ts_mask_in=mask.to(device)
            )

    def forecast_batch(self, inputs, covariates, prediction_length):
        """Return one (horizon, channels, 21 quantiles) tensor per input history."""
        # One univariate sequence per channel; equal numbers of patches batch.
        patches, groups = [], {}
        for inp in inputs:
            if not inp.numel():
                raise ValueError("Chronicle history is empty")
            for channel in inp.float().T:
                values, mask = self._patches(channel[None])
                groups.setdefault(values.shape[1], []).append(len(patches))
                patches.append((values[0], mask[0]))

        median = QUANTILE_LEVELS.index(0.5)
        keep = self.context_length // self.model.config.patch_len
        forecasts = [None] * len(patches)
        for idx in groups.values():
            for b in range(0, len(idx), self.batch_size):
                chunk = idx[b : b + self.batch_size]
                values = torch.stack([patches[i][0] for i in chunk])
                mask = torch.stack([patches[i][1] for i in chunk])
                steps = []
                for _ in range(-(-prediction_length // self.model.config.patch_len)):
                    # (B, N, P, Q): the last position predicts the next patch.
                    _, quantiles = self._forward(values, mask)
                    step = quantiles[:, -1].float().cpu()
                    steps.append(step)
                    values = torch.cat([values, step[:, None, :, median]], 1)[:, -keep:]
                    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)[:, -keep:]
                out = torch.cat(steps, dim=1)[:, :prediction_length]  # (B, H, Q)
                for i, o in zip(chunk, out):
                    forecasts[i] = o
        if not all(torch.isfinite(f).all() for f in forecasts):
            raise ValueError("Chronicle produced non-finite forecasts")

        outputs, start = [], 0
        for inp in inputs:
            n = inp.shape[1]
            outputs.append(torch.stack(forecasts[start : start + n], dim=1))
            start += n
        return outputs

    def time_embed_batch(self, inputs):
        """One (patches, C * D) array per (T, C) input."""
        captured = {}
        handle = self.model.final_norm.register_forward_hook(
            lambda _, __, out: captured.update(h=out)
        )

        def embed(x):  # (B, T, C) -> B windows of (patches, C * D)
            # One sequence per channel: (B, T, C) -> (B * C, T)
            values, mask = self._patches(x.float().transpose(1, 2).flatten(0, 1))
            self._forward(values, mask)
            h = captured["h"][:, 1:].float().cpu()  # without the BOS position
            # (B * C, N, D) -> (B, N, C * D)
            return h.unflatten(0, (len(x), -1)).transpose(1, 2).flatten(2)

        try:
            batch_size = max(1, self.batch_size // inputs[0].shape[-1])
            return embed_in_batches(inputs, embed, batch_size)
        finally:
            handle.remove()
