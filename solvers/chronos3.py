"""Chronos-3 solver for the TSFM benchmark (local inference), with text.

Directly supports:
  - forecasting : zero-shot via ``predict_quantiles``, or ``predict_df`` for
    the windows that come with text

Additionally provides:
  - ``time_embed_batch``: encoder embeddings of the context patches, which the
    base solver mean-pools for classification.

Chronos-3 reads up to 32768 steps. Its inputs and embeddings are those of
Chronos-2: see :class:`benchmark_utils.chronos.ChronosSolver`.

Text
----
A Chronos-3 checkpoint can be steered by text, but only reads statements in
fixed sentence forms. An LLM, upstream's ``Translator``, writes the text of a
window as such statements when ``translator`` names where to call it:
``"anthropic"`` for the Claude API (:mod:`benchmark_utils.chronos3_translator`,
with ``ANTHROPIC_API_KEY``) or ``"aws"`` for Amazon Bedrock (upstream's
``BedrockTranslator``, with the AWS credentials of boto3). ``translator_model``
is the model id there; None takes Claude Opus 5.5, which upstream evaluated
its translations with. Off by default (``translator=None``).

Text is read for a univariate window without numerical covariates whose
``covariates.text`` comes with the dates of its series (Context is Key; a text
of several named fields is given as these fields). The latest text known at
the cutoff is translated, one billed request per window.

The translator is loaded with the model in ``set_objective`` (untimed), so a
missing package or credential shows before any forecast. With text, upstream
forecasts each item on its own, without its accuracy options, and clips the
forecast at a stated floor and ceiling. Any other window, and a horizon
upstream cannot forecast in one pass, is forecast without text.

References
----------
    https://github.com/amazon-science/chronos-forecasting
"""

import pandas as pd
import torch
from chronos import Chronos3Pipeline
from chronos.chronos3.text import ForecastTexts

from benchmark_utils.chronos import ChronosSolver
from benchmark_utils.covariates import text_fields

# Where a translator calls its LLM, and the model it asks by default.
TRANSLATORS = {
    "anthropic": "claude-opus-5-5",
    "aws": "us.anthropic.claude-opus-5-5",
}


def load_translator(kind, model, **kwargs):
    """The ``Translator`` of ``chronos.chronos3.text`` on ``kind``.

    Parameters
    ----------
    kind : str
        ``"anthropic"`` (Claude API) or ``"aws"`` (Amazon Bedrock).
    model : str or None
        Model id on that platform; None for its default.
    **kwargs
        Passed to the translator (``text_version``, ``context_length``).
    """
    if kind not in TRANSLATORS:
        raise ValueError(f"Unknown translator {kind!r}; one of {sorted(TRANSLATORS)}.")
    model = model or TRANSLATORS[kind]
    if kind == "anthropic":
        from benchmark_utils.chronos3_translator import AnthropicTranslator

        return AnthropicTranslator(model, **kwargs)
    from chronos.chronos3.text import BedrockTranslator

    return BedrockTranslator(model, **kwargs)


class Solver(ChronosSolver):
    """Chronos-3 zero-shot solver.

    Parameters
    ----------
    size : str
        Checkpoint: "tiny", "mini", "small", "base" or "large".
    cross_learning : bool
        Share information across the series of a batch.
    translator : str or None
        ``"anthropic"`` or ``"aws"``: where an LLM translates the free text of
        a window; None for no translation.
    translator_model : str or None
        The model id of the translator, None for its default.
    """

    name = "Chronos3"

    parameters = {
        "size": ["base"],
        "translator": [None],
        "translator_model": [None],
    }

    @property
    def model_id(self):
        return f"amazon/chronos-3-{self.size}"

    def _translator_key(self):
        """What tells two loaded pipelines apart besides the checkpoint."""
        return f"{self.translator}/{self.translator_model}"

    def set_objective(self, X_train, y_train, task, **meta):
        super().set_objective(X_train, y_train, task, **meta)
        # The pipeline is kept from one dataset to the next, with what it
        # translated; the translator follows the parameters of this run.
        if (
            getattr(self.model, "benchmark_translator_key", None)
            != self._translator_key()
        ):
            self.model.benchmark_translator = None
            if self.translator is not None:
                self.model.benchmark_translator = load_translator(
                    self.translator,
                    self.translator_model,
                    text_version=self.model.model.text_config.text_version,
                    context_length=self.model.model_context_length,
                )
            self.model.benchmark_translator_key = self._translator_key()
            self.model.benchmark_translations = {}

    def load_model(self, device, dtype):
        # Without dtype, the pipeline keeps the float16 checkpoint on CUDA.
        return Chronos3Pipeline.from_pretrained(self.model_id, device_map=device)

    def _text_plan(self, inp, cov):
        """The text a window is forecast with, and the dates of the window;
        None for no text."""
        if self.translator is None or inp.shape[1] != 1:
            return None
        context = getattr(cov, "text", None)
        if context is None or not len(context[0]):
            return None
        if cov.hist_covars is not None or cov.future_covars is not None:
            return None
        context = context[0]
        if context.timestamps is None:
            return None
        return context.texts[-1], context.timestamps[: len(inp)]

    def _translate(self, frame, texts, prediction_length):
        """The ``ForecastTexts`` of dated windows, asking the LLM once per
        window: the leakage probe forecasts every window a second time."""
        translator = self.model.benchmark_translator
        cache, keys = self.model.benchmark_translations, {}
        for item_id, group in frame.groupby("item_id"):
            keys[item_id] = (
                texts[item_id],
                prediction_length,
                str(group["timestamp"].iloc[-1]),
                group["target"].to_numpy().tobytes(),
            )
        missing = {
            i: text_fields(texts[i]) for i, key in keys.items() if key not in cache
        }
        freq = None
        # A call takes texts with the same named fields.
        for names in {tuple(fields) for fields in missing.values()}:
            group = {i: f for i, f in missing.items() if tuple(f) == names}
            new = translator.translate_df(
                frame[frame["item_id"].isin(group)], group, prediction_length
            )
            freq = new.freq
            for item_id in group:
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
        frames, texts = [], {}
        for i, (inp, (text, timestamps)) in enumerate(zip(inputs, plans)):
            item_id = f"{i:08d}"
            texts[item_id] = text
            frames.append(
                pd.DataFrame(
                    {
                        "item_id": item_id,
                        "timestamp": pd.DatetimeIndex(timestamps),
                        "target": inp[:, 0].numpy(),
                    }
                )
            )
        frame = pd.concat(frames, ignore_index=True)
        forecast_texts = self._translate(frame, texts, prediction_length)
        with torch.no_grad():
            forecast = self.model.predict_df(
                frame,
                prediction_length=prediction_length,
                quantile_levels=list(self.quantile_levels),
                batch_size=self.batch_size,
                freq=forecast_texts.freq,
                text=forecast_texts,
            )
        columns = [str(q) for q in self.quantile_levels]
        values = forecast.sort_values(["item_id", "timestamp"])[columns].to_numpy()
        values = values.reshape(len(inputs), prediction_length, 1, len(columns))
        return [torch.from_numpy(v.copy()) for v in values]

    def forecast_batch(self, inputs, covariates, prediction_length):
        plans = [self._text_plan(inp, cov) for inp, cov in zip(inputs, covariates)]
        if any(plans):
            limit = self.model.max_output_patches * self.model.model_output_patch_size
            if prediction_length > limit:
                plans = [None] * len(inputs)
        # Windows with and without text are forecast apart: with text in a
        # call upstream drops cross-learning for all of its items.
        outputs = [None] * len(inputs)
        for with_text in (True, False):
            idx = [i for i, plan in enumerate(plans) if (plan is not None) == with_text]
            if not idx:
                continue
            batch = [inputs[i] for i in idx]
            if with_text:
                forecasts = self._forecast_with_text(
                    batch, [plans[i] for i in idx], prediction_length
                )
            else:
                forecasts = self._forecast(
                    batch, [covariates[i] for i in idx], prediction_length
                )
            for i, forecast in zip(idx, forecasts):
                outputs[i] = forecast
        return outputs
