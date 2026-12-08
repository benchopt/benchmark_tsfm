"""Chronos-2 and Chronos-3 solver for the TSFM benchmark (local inference).

``version`` selects the pipeline and its checkpoints. Both versions take the
same inputs and give the same embeddings; Chronos-3 reads up to 32768 steps.

Directly supports:
  - forecasting : zero-shot via ``predict_quantiles``

Additionally provides:
  - ``time_embed_batch``: encoder embeddings of the context patches, which the
    base solver mean-pools for classification.

Model loading is done in ``set_objective`` (untimed). Inference batches
(series, cutoff) pairs into ``predict_quantiles`` calls:
the pipeline accepts a list of variable-length inputs and applies
left-padding internally. Covariates go with their target as in fev-bench's
``predict_fev``, categories as strings.

Text: a Chronos-3 checkpoint reads statements in fixed sentence forms, which
its ``Translator`` (an LLM) writes from plain text. With ``use_text``, the
structured effects of GIFT-Eval-CTX (``covariates.text``) are turned into
these statements by rule (:mod:`benchmark_utils.gift_eval_ctx`) and given
through ``predict_df``; any other text is ignored. With text, upstream
forecasts each item on its own, without its accuracy options, and clips the
forecast at the stated floor and ceiling; a window with numerical covariates
or a horizon it cannot forecast in one pass is forecast without text.

References
----------
    https://github.com/amazon-science/chronos-forecasting
"""

import sys

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline, Chronos3Pipeline
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement
from einops import rearrange

from benchmark_utils.base_solver import (
    BaseTSFMSolver,
    LinearProbeHead,
    embed_in_batches,
)
from benchmark_utils.forecasting_constants import (
    CANONICAL_QUANTILE_LEVELS,
    safe_freq,
)
from benchmark_utils.gift_eval_ctx import chronos3_statements, parse_effects


class Solver(LinearProbeHead, BaseTSFMSolver):
    """Chronos-2 and Chronos-3 zero-shot solver.

    Parameters
    ----------
    version : str
        Checkpoint: "2" (the leaderboard Chronos-2) or "2-small" for
        Chronos-2, "3-tiny", "3-mini", "3-small", "3-base" or "3-large" for
        Chronos-3.
    cross_learning : bool
        Share information across the series of a batch.
    use_text : bool
        Chronos-3 only: read the structured effects of a GIFT-Eval-CTX window.
    """

    name = "Chronos2"

    # Chronos-2 batches internally, so each call gets a whole window group.
    inference_batch_size = sys.maxsize
    batch_size = 100

    requirements = ["pip::chronos-forecasting>=3.0", "pip::einops"]

    parameters = {
        "version": ["2", "3-base"],
        "cross_learning": [True],
        "use_text": [True],
    }

    @property
    def supported_tasks(self):
        return {"forecasting", "classification", "anomaly_detection"}

    @property
    def model_id(self):
        if self.version == "2":
            return "amazon/chronos-2"
        org = "amazon" if self.version.startswith("3") else "autogluon"
        return f"{org}/chronos-{self.version}"

    def load_model(self, device, dtype):
        if self.version.startswith("3"):
            # Without dtype, the pipeline keeps the float16 checkpoint on CUDA.
            return Chronos3Pipeline.from_pretrained(self.model_id, device_map=device)
        return Chronos2Pipeline.from_pretrained(
            self.model_id, device_map=device, dtype=dtype
        )

    @property
    def quantile_levels(self):
        # predict_quantiles slices the native grid, no interpolation.
        return CANONICAL_QUANTILE_LEVELS

    def _statements(self, inp, cov, prediction_length):
        """The Chronos-3 statements of a window, empty when it has none."""
        if not self.use_text or not str(self.version).startswith("3"):
            return ()
        text = getattr(cov, "text", None)
        if text is None or not len(text[0]) or inp.shape[1] != 1:
            return ()
        if cov.hist_covars is not None or cov.future_covars is not None:
            return ()
        effects = parse_effects(text[0].texts[-1])
        if effects is None:
            return ()
        history = inp[:, 0].numpy()
        return tuple(
            Statement(**fields)
            for fields in chronos3_statements(effects, history, prediction_length)
        )

    def _forecast_with_text(self, inputs, statements, prediction_length):
        """Forecast univariate windows with their statements through predict_df."""
        freq = safe_freq(self.meta.get("freq"))
        frames, items = [], {}
        for i, (inp, item) in enumerate(zip(inputs, statements)):
            timestamps = pd.date_range("2000-01-01", periods=len(inp), freq=freq)
            frames.append(
                pd.DataFrame(
                    {
                        "item_id": f"{i:08d}",
                        "timestamp": timestamps,
                        "target": inp[:, 0].numpy(),
                    }
                )
            )
            if item:
                items[f"{i:08d}"] = ItemTranslation(timestamps[-1], item)
        texts = ForecastTexts(
            freq=freq,
            prediction_length=prediction_length,
            text_version=self.model.model.text_config.text_version,
            items=items,
        )
        with torch.no_grad():
            forecast = self.model.predict_df(
                pd.concat(frames, ignore_index=True),
                prediction_length=prediction_length,
                quantile_levels=list(self.quantile_levels),
                batch_size=self.batch_size,
                freq=freq,
                text=texts,
            )
        columns = [str(q) for q in self.quantile_levels]
        values = forecast.sort_values(["item_id", "timestamp"])[columns].to_numpy()
        values = values.reshape(len(inputs), prediction_length, 1, len(columns))
        return [torch.from_numpy(v.copy()) for v in values]

    def forecast_batch(self, inputs, covariates, prediction_length):
        statements = [
            self._statements(inp, cov, prediction_length)
            for inp, cov in zip(inputs, covariates)
        ]
        if any(statements):
            limit = self.model.max_output_patches * self.model.model_output_patch_size
            if prediction_length <= limit:
                # Windows with and without text are forecast apart: with text
                # in a call, upstream drops cross-learning for all of its items.
                with_text = [i for i, item in enumerate(statements) if item]
                rest = [i for i, item in enumerate(statements) if not item]
                outputs = [None] * len(inputs)
                forecasts = self._forecast_with_text(
                    [inputs[i] for i in with_text],
                    [statements[i] for i in with_text],
                    prediction_length,
                )
                for i, forecast in zip(with_text, forecasts):
                    outputs[i] = forecast
                if rest:
                    forecasts = self._forecast(
                        [inputs[i] for i in rest],
                        [covariates[i] for i in rest],
                        prediction_length,
                    )
                    for i, forecast in zip(rest, forecasts):
                        outputs[i] = forecast
                return outputs
        return self._forecast(inputs, covariates, prediction_length)

    def _forecast(self, inputs, covariates, prediction_length):
        # inputs: list of (T, C) tensors; Chronos-2 expects (C, T)
        chrono_inputs = []
        for inp, cov in zip(inputs, covariates):
            past, future = {}, {}
            for kind, arrays, categorical in (
                ("hist", cov.hist_covars, cov.hist_categorical),
                ("future", cov.future_covars, cov.future_categorical),
            ):
                if arrays is None:
                    continue
                for j, col in enumerate(np.asarray(arrays[0]).T):
                    if categorical is not None and categorical[j]:
                        col = col.astype(str)
                    past[f"{kind}_{j}"] = col[: len(inp)]
                    if kind == "future":
                        future[f"{kind}_{j}"] = col[len(inp) :]
            chrono_inputs.append(
                {"target": inp.T, "past_covariates": past, "future_covariates": future}
            )
        while True:
            try:
                with torch.no_grad():
                    output, _ = self.model.predict_quantiles(
                        chrono_inputs,
                        prediction_length=prediction_length,
                        quantile_levels=list(self.quantile_levels),
                        batch_size=self.batch_size,
                        cross_learning=self.cross_learning,
                    )
                break
            except torch.OutOfMemoryError:
                # Halve the rows per forward pass; later calls keep the smaller size.
                if self.batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                self.batch_size //= 2
        return [rearrange(pred, "c h q -> h c q") for pred in output]

    def time_embed_batch(self, inputs):
        """One (patches, C * D) array per (T, C) input."""

        def embed(x):  # (B, T, C) -> B windows of (patches, C * D)
            # Chronos treats NaN as missing, but +/-inf would make it all NaN.
            x = torch.where(torch.isfinite(x), x, torch.nan)
            with torch.no_grad():
                embeddings, _ = self.model.embed(x.transpose(1, 2))  # (C, P + 2, D)
            # The last two tokens are [REG] and the output patch.
            emb = torch.stack(list(embeddings))[:, :, :-2].float().cpu()
            return rearrange(emb, "b c p d -> b p (c d)")

        return embed_in_batches(inputs, embed, 256)
