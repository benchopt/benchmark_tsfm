"""Context is Key: forecasting tasks that need their textual context.

Context is Key (CiK) holds 71 tasks of 5 instances each, built so that a good
forecast cannot be made from the history alone: the text gives the missing
piece, such as a coming event, a constraint on the values, a causal relation
or what a past anomaly was. Every instance is a univariate history with its
timestamps, the future to forecast, and up to three texts: ``background``,
``scenario`` and ``constraints``.

One dataset is the instances of a task (``task_name``) that share a horizon. Every
instance is its own series, forecast once at the end of its history. Its texts
go to ``covariates.text`` as one text of three named fields
(:func:`benchmark_utils.covariates.labelled_text`), known at the cutoff, with
the timestamps of the history and of the horizon. Solvers that cannot read
text ignore it.

The 5 instances of 9 tasks differ in their horizon: ``prediction_length=None``
takes the most frequent one (the shortest of several), and the others are
reached with ``prediction_length``. ``split`` is ``"test"``, the current
version of the benchmark, or ``"ICML2025"``, the one of the paper.

The metrics are those of the other forecasting datasets. CiK's own score, the
RCRPS, also weighs a region of interest and penalizes the violation of the
stated constraints; it is not computed here.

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
freq            : str  (pandas alias)
seasonality     : int  (seasonal period used for MASE)

References:
    https://huggingface.co/datasets/ServiceNow/context-is-key
    https://arxiv.org/abs/2410.18959
"""

from io import StringIO

import numpy as np
import pandas as pd
from benchopt import BaseDataset
from huggingface_hub import hf_hub_download

from benchmark_utils.covariates import Covariates, TextContext, labelled_text
from benchmark_utils.forecasting_constants import FORECASTING_METRICS

REPO = "ServiceNow/context-is-key"
REVISION = "32da467ade142a16d099675e78b1129745c5ef7d"
SPLITS = ("test", "ICML2025")
TEXT_FIELDS = ("background", "scenario", "constraints")


def load_instances(split="test", columns=None):
    """The benchmark table of a split, one row per instance."""
    path = hf_hub_download(
        REPO,
        f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
    return pd.read_parquet(path, columns=columns)


def read_series(frame_json):
    """The target (the last column) and the timestamps of a stored frame."""
    frame = pd.read_json(StringIO(frame_json))
    values = frame[frame.columns[-1]].to_numpy(np.float32)
    return values, frame.index.to_numpy()


class Dataset(BaseDataset):
    """Context is Key instances of one task.

    Parameters
    ----------
    task_name : str
        A CiK task, e.g. ``"ElectricityIncreaseInPredictionTask"``.
    prediction_length : int or None
        The horizon of the instances to keep; ``None`` takes the most
        frequent one of the task.
    split : str
        ``"test"`` or ``"ICML2025"``.
    debug : bool
        If True, keep the first 2 instances.
    """

    name = "ContextIsKey"
    # Read by the solvers' skip without loading the data.
    task = "forecasting"

    requirements = ["pip::huggingface-hub", "pip::pandas", "pip::pyarrow"]

    parameters = {
        "task_name": ["ElectricityIncreaseInPredictionTask"],
        "prediction_length": [None],
        "split": ["test"],
        "debug": [False],
    }

    prepare_cache_ignore = ("task_name", "prediction_length", "debug")

    @classmethod
    def get_all_parameter_values(cls, name):
        if name == "task_name":
            return sorted(load_instances(columns=["name"])["name"].unique())
        if name == "split":
            return list(SPLITS)
        return None

    def prepare(self):
        load_instances(self.split, columns=["name"])

    def get_data(self):
        if self.split not in SPLITS:
            raise ValueError(f"Unknown split {self.split!r}; one of {SPLITS}.")
        df = load_instances(self.split)
        df = df[df["name"] == self.task_name].sort_values("seed")
        if df.empty:
            raise ValueError(f"Context is Key has no task {self.task_name!r}.")

        instances = []
        for row in df.itertuples():
            history, past_time = read_series(row.past_time)
            future, future_time = read_series(row.future_time)
            instances.append((row, history, future, past_time, future_time))
        horizons = pd.Series([len(future) for _, _, future, _, _ in instances])
        pred_len = self.prediction_length
        if pred_len is None:
            # The most frequent horizon, the shortest of several.
            pred_len = int(horizons.value_counts().sort_index().idxmax())
        instances = [i for i in instances if len(i[2]) == pred_len]
        if not instances:
            raise ValueError(
                f"No instance of {self.task_name!r} has a horizon of {pred_len}; "
                f"its horizons are {sorted(set(horizons))}."
            )
        if self.debug:
            instances = instances[:2]

        X_train, X_test, y_test, cutoffs, texts, freqs = [], [], [], [], [], set()
        for row, history, future, past_time, future_time in instances:
            series = np.concatenate([history, future])[:, None]
            timestamps = np.concatenate([past_time, future_time])
            X_train.append(series[: len(history)])
            X_test.append(series)
            y_test.append(series[None, len(history) :])
            cutoffs.append([len(history)])
            text = labelled_text(
                {name: getattr(row, name) or "" for name in TEXT_FIELDS}
            )
            texts.append(TextContext(np.array([len(history)]), [text], timestamps))
            freqs.add(pd.infer_freq(pd.DatetimeIndex(timestamps)))
        (freq,) = freqs
        seasonality = int(instances[0][0].seasonal_period)

        return dict(
            X_train=X_train,
            y_train=None,
            X_test=X_test,
            y_test=y_test,
            cutoff_indexes=cutoffs,
            covariates=Covariates(text=texts),
            task=self.task,
            metrics=list(FORECASTING_METRICS),
            prediction_length=pred_len,
            freq=freq,
            seasonality=seasonality if seasonality > 0 else 1,
        )
