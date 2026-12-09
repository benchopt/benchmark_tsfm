"""Time-MMD forecasting datasets, with their dated text context.

Time-MMD pairs one numerical series per domain with texts about it: excerpts
of reports and of web search results, each with the period it covers. This
dataset forecasts the default target of a domain (``OT``) and passes the
texts as ``covariates.text``, with the dates of the steps: a window gets the
texts whose period ended before its cutoff, and solvers that cannot read text
ignore them.

The domains are monthly (Agriculture, Economy, Security, SocialGood,
Traffic), weekly (Climate, Energy, Health_AFR, Health_US) or daily
(Environment). As in MM-TSFlib, the default horizon is 6, 12 and 48 steps
for these frequencies, and the evaluation windows are non-overlapping and
cover the last fifth of the series. ``text_source`` selects the texts:
``"report"``, ``"search"`` or ``"both"``. Only the ``fact`` field is kept,
not the predictions an LLM wrote from it, and entries without a fact are
dropped. The other numerical columns of a domain are not used.

A text is dated by the period it covers, not by its publication, and some
reports state a value observed just after their period: the last Energy
report before a cutoff gives the price of the first step to forecast. So a
text is held back ``text_lag`` more steps, one by default; ``text_lag=0``
gives the texts as Time-MMD dates them.

Data contract output
--------------------
X_train         : List[np.ndarray (T0, 1)]    history before the first cutoff
y_train         : None
X_test          : List[np.ndarray (T, 1)]     full series — model uses
                                              ``x[:cutoff]`` as history
cutoff_indexes  : List[List[int]]
y_test          : List[np.ndarray (n_cutoffs, H, 1)]
covariates      : Covariates                  text: one TextContext per series
task            : "forecasting"
prediction_length : int
freq            : str  ("M", "W", "D")
seasonality     : int  (seasonal period used for MASE)

References:
    https://github.com/AdityaLab/Time-MMD
    https://arxiv.org/abs/2406.08627
"""

import numpy as np
import pandas as pd
import pooch
from benchopt import BaseDataset, config

from benchmark_utils.covariates import Covariates, TextContext
from benchmark_utils.forecasting_constants import FORECASTING_METRICS, from_pandas
from benchmark_utils.windowing import build_forecasting_data

COMMIT = "00281e2d86058286d5548b15a7670e8eda57ef62"
URL = f"https://github.com/AdityaLab/Time-MMD/archive/{COMMIT}.zip"
SHA256 = "e3bd64ffaf205edff94181435d99c57cc97cb3b12a142e09f7b4d616055cdc7a"

DOMAINS = (
    "Agriculture",
    "Climate",
    "Economy",
    "Energy",
    "Environment",
    "Health_AFR",
    "Health_US",
    "Security",
    "SocialGood",
    "Traffic",
)
TEXT_SOURCES = {"report": ("report",), "search": ("search",)}
TEXT_SOURCES["both"] = ("report", "search")
# Median days between two steps -> pandas alias and MM-TSFlib's shortest horizon.
FREQUENCIES = {1: ("D", 48), 7: ("W", 12), 30: ("M", 6), 31: ("M", 6)}
TEST_RATIO = 0.2


def fetch_time_mmd():
    """Download the pinned Time-MMD archive once; return its root directory."""
    path = config.get_data_path("time_mmd")
    pooch.retrieve(
        URL,
        known_hash=SHA256,
        fname=f"Time-MMD-{COMMIT}.zip",
        path=path,
        processor=pooch.Unzip(extract_dir="."),
    )
    return path / f"Time-MMD-{COMMIT}"


def load_target(numerical):
    """The target of a domain, in time order, between its first and last
    observed values.

    Returns the (T,) values, with NaN where missing or infinite, and the (T,)
    start and end dates of the steps.
    """
    start = "start_date" if "start_date" in numerical else "date"
    df = numerical.assign(
        start=pd.to_datetime(numerical[start]),
        end=pd.to_datetime(numerical["end_date"]),
    ).sort_values("start")
    values = pd.to_numeric(df["OT"], errors="coerce").to_numpy(np.float32)
    values[~np.isfinite(values)] = np.nan
    observed = np.flatnonzero(np.isfinite(values))
    keep = slice(observed[0], observed[-1] + 1)
    return values[keep], df["start"].to_numpy()[keep], df["end"].to_numpy()[keep]


def text_context(texts, step_end, lag=0, timestamps=None):
    """Date the texts on the steps of a series.

    Parameters
    ----------
    texts : pd.DataFrame
        With the ``end_date`` and ``fact`` columns of Time-MMD.
    step_end : np.ndarray (T,) of datetime64
        Last day of each step of the series.
    lag : int
        Steps to hold each text back.
    timestamps : np.ndarray (T,) of datetime64 or None
        First day of each step, kept on the context.

    Returns
    -------
    TextContext
        A text is available from the first cutoff whose history covers its
        period: the step after the first one ending on or after ``end_date``,
        ``lag`` steps later.
    """
    fact = texts["fact"].fillna("").astype(str).str.strip()
    keep = (fact != "") & ~fact.str.startswith("NA")
    end = pd.to_datetime(texts.loc[keep, "end_date"]).to_numpy()
    order = np.argsort(end, kind="stable")
    available = np.searchsorted(step_end, end[order], side="left") + 1 + lag
    return TextContext(available, fact[keep].to_numpy()[order].tolist(), timestamps)


class Dataset(BaseDataset):
    """Time-MMD target series of one domain, with text context.

    Parameters
    ----------
    domain : str
        One of the ten Time-MMD domains.
    text_source : str
        ``"report"``, ``"search"`` or ``"both"``.
    text_lag : int
        Steps a text is held back after the end of its period.
    prediction_length : int or None
        Forecast horizon; ``None`` takes MM-TSFlib's shortest one for the
        frequency of the domain.
    n_windows : int or None
        Number of evaluation windows; ``None`` covers the last fifth of the
        series.
    debug : bool
        If True, keep a single window.
    """

    name = "TimeMMD"
    # Read by the solvers' skip without loading the data.
    task = "forecasting"

    requirements = ["pip::pooch", "pip::pandas"]

    parameters = {
        "domain": ["Energy"],
        "text_source": ["report"],
        "text_lag": [1],
        "prediction_length": [None],
        "n_windows": [None],
        "debug": [False],
    }

    prepare_cache_ignore = (
        "text_source",
        "text_lag",
        "prediction_length",
        "n_windows",
        "debug",
    )

    @classmethod
    def get_all_parameter_values(cls, name):
        if name == "domain":
            return list(DOMAINS)
        if name == "text_source":
            return list(TEXT_SOURCES)
        return None

    def prepare(self):
        fetch_time_mmd()

    def get_data(self):
        if self.domain not in DOMAINS:
            raise ValueError(
                f"Unknown domain {self.domain!r}; expected one of {DOMAINS}."
            )
        root = fetch_time_mmd()
        numerical = pd.read_csv(root / "numerical" / self.domain / f"{self.domain}.csv")
        values, step_start, step_end = load_target(numerical)

        step_days = int(np.median(np.diff(step_start) / np.timedelta64(1, "D")))
        alias, default_horizon = FREQUENCIES[step_days]
        freq, seasonality, _ = from_pandas(alias)
        pred_len = self.prediction_length or default_horizon
        n_windows = self.n_windows
        if n_windows is None:
            n_windows = max(1, int(TEST_RATIO * len(values)) // pred_len)

        texts = pd.concat(
            pd.read_csv(root / "textual" / self.domain / f"{self.domain}_{kind}.csv")
            for kind in TEXT_SOURCES[self.text_source]
        )
        context = text_context(texts, step_end, self.text_lag, step_start)
        covariates = Covariates(text=[context])

        return dict(
            **build_forecasting_data(
                [values[:, None]],
                prediction_length=pred_len,
                n_windows=n_windows,
                debug=self.debug,
                covariates=covariates,
            ),
            task=self.task,
            metrics=list(FORECASTING_METRICS),
            prediction_length=pred_len,
            freq=freq,
            seasonality=seasonality,
        )
