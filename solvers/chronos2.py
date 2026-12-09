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
its ``Translator`` (an LLM) writes from plain text. With text, upstream
forecasts each item on its own, without its accuracy options, and clips the
forecast at a stated floor and ceiling. A univariate window without numerical
covariates gets its ``covariates.text`` in one of two ways; any other window,
and a horizon upstream cannot forecast in one pass, is forecast without text.

- With ``use_text``, the structured effects of GIFT-Eval-CTX are turned into
  statements by rule (:mod:`benchmark_utils.gift_eval_ctx`), without an LLM.
- With ``translator="anthropic"`` (or ``"anthropic/<model id>"``), any other
  text that comes with the dates of its series (Time-MMD) is translated on the
  Claude API (:mod:`benchmark_utils.chronos3_translator`): its latest text
  known at the cutoff, one billed request per window, with the credentials of
  the environment (``ANTHROPIC_API_KEY``). Off by default.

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
    translator : str or None
        Chronos-3 only: ``"anthropic"`` or ``"anthropic/<model id>"`` to have
        the free text of a window translated on the Claude API.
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
        "translator": [None],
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

    def _text_plan(self, inp, cov, prediction_length):
        """How a window reads its text: ``("rules", statements)``,
        ``("llm", text, timestamps)`` or None for no text."""
        if not str(self.version).startswith("3") or inp.shape[1] != 1:
            return None
        context = getattr(cov, "text", None)
        if context is None or not len(context[0]):
            return None
        if cov.hist_covars is not None or cov.future_covars is not None:
            return None
        context = context[0]
        effects = parse_effects(context.texts[-1])
        if effects is not None:
            if not self.use_text:
                return None
            history = inp[:, 0].numpy()
            statements = tuple(
                Statement(**fields)
                for fields in chronos3_statements(effects, history, prediction_length)
            )
            return ("rules", statements) if statements else None
        if self.translator is None or context.timestamps is None:
            return None
        return ("llm", context.texts[-1], context.timestamps[: len(inp)])

    def _translator(self):
        """The LLM translator, kept with its translations on the pipeline."""
        if not hasattr(self.model, "benchmark_translator"):
            from benchmark_utils.chronos3_translator import AnthropicTranslator

            kind, _, model = str(self.translator).partition("/")
            if kind != "anthropic":
                raise ValueError(f"Unknown translator {self.translator!r}")
            self.model.benchmark_translator = AnthropicTranslator(
                **({"model": model} if model else {}),
                text_version=self.model.model.text_config.text_version,
                context_length=self.model.model_context_length,
            )
            self.model.benchmark_translations = {}
        return self.model.benchmark_translator

    def _translate(self, frame, texts, prediction_length):
        """The ``ForecastTexts`` of dated windows, asking the LLM once per
        window: the leakage probe forecasts every window a second time."""
        translator, items = self._translator(), {}
        cache, keys = self.model.benchmark_translations, {}
        for item_id, group in frame.groupby("item_id"):
            values = group["target"].to_numpy()
            keys[item_id] = (
                texts[item_id],
                prediction_length,
                str(group["timestamp"].iloc[-1]),
                values.tobytes(),
            )
        missing = {i: texts[i] for i, key in keys.items() if key not in cache}
        freq = None
        if missing:
            new = translator.translate_df(
                frame[frame["item_id"].isin(missing)], missing, prediction_length
            )
            freq = new.freq
            for item_id in missing:
                cache[keys[item_id]] = new.items.get(item_id)
        items = {i: cache[key] for i, key in keys.items() if cache[key] is not None}
        return ForecastTexts(
            freq=freq or pd.infer_freq(frame["timestamp"].iloc[:10]),
            prediction_length=prediction_length,
            text_version=translator.text_version,
            items=items,
        )

    def _forecast_with_text(self, inputs, plans, prediction_length):
        """Forecast univariate windows with their text through predict_df."""
        freq = safe_freq(self.meta.get("freq"))
        dated = plans[0][0] == "llm"
        frames, items, texts = [], {}, {}
        for i, (inp, plan) in enumerate(zip(inputs, plans)):
            item_id = f"{i:08d}"
            if dated:
                timestamps, texts[item_id] = pd.DatetimeIndex(plan[2]), plan[1]
            else:
                timestamps = pd.date_range("2000-01-01", periods=len(inp), freq=freq)
                items[item_id] = ItemTranslation(timestamps[-1], plan[1])
            frames.append(
                pd.DataFrame(
                    {
                        "item_id": item_id,
                        "timestamp": timestamps,
                        "target": inp[:, 0].numpy(),
                    }
                )
            )
        frame = pd.concat(frames, ignore_index=True)
        if dated:
            forecast_texts = self._translate(frame, texts, prediction_length)
            freq = forecast_texts.freq
        else:
            forecast_texts = ForecastTexts(
                freq=freq,
                prediction_length=prediction_length,
                text_version=self.model.model.text_config.text_version,
                items=items,
            )
        with torch.no_grad():
            forecast = self.model.predict_df(
                frame,
                prediction_length=prediction_length,
                quantile_levels=list(self.quantile_levels),
                batch_size=self.batch_size,
                freq=freq,
                text=forecast_texts,
            )
        columns = [str(q) for q in self.quantile_levels]
        values = forecast.sort_values(["item_id", "timestamp"])[columns].to_numpy()
        values = values.reshape(len(inputs), prediction_length, 1, len(columns))
        return [torch.from_numpy(v.copy()) for v in values]

    def forecast_batch(self, inputs, covariates, prediction_length):
        plans = [
            self._text_plan(inp, cov, prediction_length)
            for inp, cov in zip(inputs, covariates)
        ]
        if any(plans):
            limit = self.model.max_output_patches * self.model.model_output_patch_size
            if prediction_length > limit:
                plans = [None] * len(inputs)
        # Windows with rule statements, with text to translate and without
        # text are forecast apart: they differ in their timestamps, and with
        # text in a call upstream drops cross-learning for all of its items.
        outputs = [None] * len(inputs)
        for kind in ("rules", "llm", None):
            idx = [i for i, plan in enumerate(plans) if (plan and plan[0]) == kind]
            if not idx:
                continue
            batch = [inputs[i] for i in idx]
            if kind is None:
                forecasts = self._forecast(
                    batch, [covariates[i] for i in idx], prediction_length
                )
            else:
                forecasts = self._forecast_with_text(
                    batch, [plans[i] for i in idx], prediction_length
                )
            for i, forecast in zip(idx, forecasts):
                outputs[i] = forecast
        return outputs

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
