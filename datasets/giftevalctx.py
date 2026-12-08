"""GIFT-Eval-CTX: forecasting with a structured description of the future.

GIFT-Eval-CTX holds 10,000 forecast instances drawn from the test regions of
20 GIFT-Eval datasets. Each has a univariate history, the future to forecast
and *structured effects* derived from that realized future: ``macro``
describes the whole horizon (trend segments, seasonality, range of levels)
and ``micro`` its localized events (excursions, mean shifts, seasonal
changes), with levels in percent of the range of the history. The benchmark
asks whether a model can turn such verified information about the future into
numbers, so the context is informative about the target by design.

One dataset is the instances of a ``dataset_name`` and a ``term``, which share
a frequency and a horizon. Every instance is its own series, forecast once at
the end of its history. Its effects go to ``covariates.text`` as one text
known at the cutoff, written as the reference prompt gives them to an LLM:
the effects as JSON, then the range of levels in the units of the series.
``context`` selects ``"macro_micro"``, ``"macro"`` or ``"none"``; solvers that
cannot read text ignore it either way.

Missing values of a history are imputed and their locations returned as
``nan_mask``; futures have none. The seasonality is GIFT-Eval's, as in the
reference MASE.

Data contract output
--------------------
X_train         : List[np.ndarray (T0, 1)]    the histories
y_train         : None
X_test          : List[np.ndarray (T0 + H, 1)]  history then future — model
                                              uses ``x[:cutoff]`` as history
cutoff_indexes  : List[List[int]]             one cutoff per series, ``T0``
y_test          : List[np.ndarray (1, H, 1)]
covariates      : Covariates                  text: one TextContext per series
task            : "forecasting"
prediction_length : int
freq            : str
seasonality     : int  (seasonal period used for MASE)

References:
    https://huggingface.co/datasets/Salesforce/GiftEvalCTX
    https://arxiv.org/abs/2610.17794
"""

import json

import numpy as np
import pandas as pd
from benchopt import BaseDataset
from huggingface_hub import hf_hub_download

from benchmark_utils.covariates import Covariates, TextContext
from benchmark_utils.forecasting_constants import (
    FORECASTING_METRICS,
    gift_eval_seasonality,
)
from benchmark_utils.windowing import impute_nan

REPO = "Salesforce/GiftEvalCTX"
REVISION = "2a5700f2f23f90e2c912e9405b9217d46655abf5"
FILENAME = "data/structured_effects.parquet"
CONTEXTS = ("macro_micro", "macro", "none")
TERMS = ("short", "medium", "long")


def load_instances(columns=None):
    """The benchmark table, one row per instance."""
    path = hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION)
    return pd.read_parquet(path, columns=columns)


def effects_text(macro, micro, history, context="macro_micro"):
    """The structured effects of an instance, as the reference prompt words them.

    Parameters
    ----------
    macro, micro : str
        The JSON strings of the instance.
    history : np.ndarray (T,)
        Its history, possibly with NaN.
    context : str
        ``"macro_micro"`` or ``"macro"``.
    """
    effects = {"macro": json.loads(macro)}
    if context == "macro_micro":
        effects["micro"] = json.loads(micro)
    text = "Structured effects (describing future behavior):\n"
    text += json.dumps(effects, indent=2)

    bounds = effects["macro"].get("level_range")
    finite = history[np.isfinite(history)]
    if bounds is not None and len(finite):
        low, span = float(finite.min()), float(finite.max() - finite.min())
        raw_low, raw_high = (low + v / 100 * span for v in bounds)
        text += (
            "\n\nThe macro level_range corresponds to the inclusive raw-value "
            f"range [{raw_low:.10g}, {raw_high:.10g}] over the forecast horizon."
        )
    return text


class Dataset(BaseDataset):
    """GIFT-Eval-CTX instances of one GIFT-Eval dataset and term.

    Parameters
    ----------
    dataset_name : str
        A GIFT-Eval-CTX dataset, e.g. ``"electricity/H"``.
    term : str
        ``"short"``, ``"medium"`` or ``"long"``; not every dataset has all.
    context : str
        The effects given as text: ``"macro_micro"``, ``"macro"`` or ``"none"``.
    debug : bool
        If True, keep the first 5 instances.
    """

    name = "GiftEvalCTX"
    # Read by the solvers' skip without loading the data.
    task = "forecasting"

    requirements = ["pip::huggingface-hub", "pip::pandas", "pip::pyarrow"]

    parameters = {
        "dataset_name": ["electricity/H"],
        "term": ["short"],
        "context": ["macro_micro"],
        "debug": [False],
    }

    prepare_cache_ignore = ("dataset_name", "term", "context", "debug")

    @classmethod
    def get_all_parameter_values(cls, name):
        if name == "dataset_name":
            return sorted(load_instances(["dataset"])["dataset"].unique())
        if name == "term":
            return list(TERMS)
        if name == "context":
            return list(CONTEXTS)
        return None

    def prepare(self):
        load_instances(["dataset"])

    def get_data(self):
        if self.context not in CONTEXTS:
            raise ValueError(f"Unknown context {self.context!r}; one of {CONTEXTS}.")
        df = load_instances()
        df = df[(df["dataset"] == self.dataset_name) & (df["term"] == self.term)]
        if df.empty:
            raise ValueError(
                f"GIFT-Eval-CTX has no {self.term!r} instance of {self.dataset_name!r}."
            )
        df = df.sort_values(["item_id", "window_id"])
        if self.debug:
            df = df.head(5)
        (pred_len,) = df["n_horizon"].unique()
        (freq,) = df["frequency"].unique()

        X_train, X_test, y_test, cutoffs, nan_mask, texts = [], [], [], [], [], []
        for row in df.itertuples():
            history = np.asarray(row.history, dtype=np.float32)
            future = np.asarray(row.future, dtype=np.float32)
            series = np.concatenate([history, future])[:, None]
            nan_mask.append(np.isnan(series))
            series = impute_nan(series, len(history))
            X_train.append(series[: len(history)])
            X_test.append(series)
            y_test.append(series[None, len(history) :])
            cutoffs.append([len(history)])
            if self.context != "none":
                text = effects_text(row.macro, row.micro, history, self.context)
                texts.append(TextContext(np.array([len(history)]), [text]))

        data = dict(
            X_train=X_train,
            y_train=None,
            X_test=X_test,
            y_test=y_test,
            cutoff_indexes=cutoffs,
            covariates=Covariates(text=texts or None),
            task=self.task,
            metrics=list(FORECASTING_METRICS),
            prediction_length=int(pred_len),
            freq=freq,
            seasonality=gift_eval_seasonality(freq),
        )
        if any(m.any() for m in nan_mask):
            data["nan_mask"] = nan_mask
        return data
