"""How public forecasting benchmarks score: one :class:`Protocol` each.

Public benchmarks agree on what a metric *is* (MASE, weighted quantile
loss, ...) but not on how they average it, treat missing values or
handle degenerate scales. A number scored "the GIFT-Eval way" can differ
from the same model's number scored "the fev way" by more than the gap
between models. :mod:`benchmark_utils.metrics` therefore implements
every metric once and reproduces each benchmark through a
:class:`Protocol`: a handful of knobs, configured here, that encode
where the benchmarks really differ. The metrics are registered as
``<protocol>_<metric>`` (e.g. ``gluonts_mase``, ``fev_sql``,
``time_crps``). Adding a benchmark means adding one :class:`Protocol`
to :data:`PROTOCOLS`.

Protocols
---------
``gluonts``
    GIFT-Eval and BOOM. Both call gluonts 0.15.1 ``evaluate_model(...,
    axis=None, mask_invalid_label=True, allow_nan_forecast=False,
    seasonality=get_seasonality(freq))`` (src/gluonts/model/evaluation.py,
    src/gluonts/ev/{metrics,stats,aggregations,ts_stats}.py).
``fev``
    fev-bench, github.com/autogluon/fev at
    edcc51ad3c1f5db6148c31a5721788afdfb703dc (src/fev/metrics.py,
    src/fev/task.py), with the ``epsilon: 1.0`` that fev-bench's
    tasks.yaml sets on WAPE and WQL.
``time``
    TIME, github.com/zqiao11/TIME at
    6d3ba1150dfe8e551bc280cba2971bdb276f4f6b
    (``compute_per_window_metrics_from_quantiles`` in
    src/timebench/evaluation/metrics.py, aggregated as in
    scripts/compute_local_leaderboard.py).

What they share
---------------
The point forecast is the 0.5 quantile. Quantile metrics use the nine
levels 0.1, ..., 0.9 (see ``metrics._level_columns`` for how they are picked
from the forecast) and the loss ``QL_q = 2 |(y - q̂) (1{q̂ >= y} - q)|``.
Scaled metrics divide by the seasonal-naive MAE ``s`` of each row's own
history ``x[:cutoff]``, one per (row, variate), where a row is one
(series, window) pair. A zero or undefined scale drops the affected
values in all three benchmarks. Missing ground-truth steps never count.
Everything is computed in float64.

Where they differ (the :class:`Protocol` knobs)
------------------------------------------------
=====================  ==============  ==============  ==============
knob                   gluonts         fev             time
=====================  ==============  ==============  ==============
``unit``               all             window          cell
``missing``            nonfinite       nan             nan
``history_nan``        pairwise        pairwise        collapse
``short_history``      lag1            undefined       undefined
``invalid_forecast``   nan             nan             propagate
``scaled_nonfinite``   drop            drop            propagate
``ratio_eps``          None            1.0             None
``zero_denominator``   ieee            ieee            nan
=====================  ==============  ==============  ==============

* ``unit``: what a value is computed over before averaging.
  ``all`` pools every (row, variate, step) into one value (gluonts
  ``axis=None``). ``window`` computes one value per (window, variate)
  over all the window's rows and steps, then takes ``np.mean`` over
  variates and then over windows, NaN propagating (fev). ``cell``
  computes one value per (row, variate), then ``np.nanmean`` over cells
  (TIME).
* ``missing``: which values count as missing in labels and history:
  NaN and ±inf (gluonts ``np.ma.masked_invalid``) or NaN only.
* ``history_nan``: ``pairwise`` skips lag pairs with a missing end, so
  the lag never spans a gap (gluonts masked arrays, fev ``nanmean`` of
  the differences). ``collapse`` removes missing values first and
  differences what is left, so the lag spans gaps (TIME).
* ``short_history``: with ``m >= len(history)``, ``lag1`` falls back to
  lag 1 when ``m > len(history)`` (gluonts ``seasonal_error``; with
  ``m == len(history)`` there is no pair and the scale is undefined),
  ``undefined`` leaves the scale undefined.
* ``invalid_forecast``: gluonts and fev raise on a NaN forecast. Here,
  ``nan`` returns NaN for every metric of the protocol and warns, so a
  broken model never gets a better number. ``propagate`` lets NaNs flow
  through the arithmetic as TIME does: a NaN step makes its cell NaN,
  which then drops out of the task mean (MAPE and sMAPE drop only the
  step).
* ``scaled_nonfinite``: ``drop`` skips non-finite scaled values (gluonts
  masked division, fev ``_safemean``). ``propagate`` is TIME's
  ``MAE / s``.
* ``ratio_eps`` and ``zero_denominator``: ND / WAPE and the weighted
  quantile loss divide by ``|y|``. ``ratio_eps=None`` divides sums
  (gluonts, TIME). A float divides means, flooring the denominator at
  ``eps`` (fev's ``np.maximum(mean |y|, epsilon)``). A zero denominator
  gives inf / NaN (``ieee``, gluonts) or NaN (``nan``, TIME).

Metrics
-------
The core metrics, per step and before the protocol's averaging, are
``mae`` (``|e|``), ``mse`` (``e²``), ``rmse`` (root of ``mse``, taken
per unit), ``mape`` (``|e| / |y|``), ``smape``
(``2 |e| / (|y| + |ŷ|)``), ``mase`` (``|e| / s``), ``nd`` (``Σ|e| /
Σ|y|``, fev's WAPE), ``wql`` (mean over levels of ``ΣQL_q / Σ|y|``,
GIFT-Eval's and TIME's CRPS, fev's WQL) and ``sql`` (mean over levels
of ``QL_q / s``, fev's SQL). ``mape`` and ``smape`` skip steps where
they are not finite (zero label), as gluonts and TIME do.

Windows (fev)
-------------
fev windows are global cutoffs shared by all series, scored one at a
time. Rows reach the metrics as (series, cutoff) pairs, so the
objective passes ``row_index``: per row, the series index and the
window's position **counted from the series end** (0 = last window).
Rows with the same position form one fev window. This matches fev
whenever the series end together, which is how the repo's loaders lay
windows out; a series with fewer windows lost its *early* ones, so it
still lines up with the others from the end.

Known deviations
----------------
* NaN or ±inf forecasts: gluonts and fev raise, we return NaN and warn
  (``invalid_forecast="nan"``). gluonts does not reject ±inf forecasts
  and drops them from scaled metrics; we treat them as invalid too.
* Precision: gluonts computes in the dtype of its inputs (often
  float32). We always use float64, so values can differ from a float32
  upstream run at the float32 rounding level (~1e-7 relative).
"""

import re
from dataclasses import dataclass

# The quantile levels every protocol scores.
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Protocol:
    """How one benchmark scores forecasts. See the module docstring."""

    name: str  # metric prefix
    label: str  # benchmark name, for messages
    # exposed metric name → core metric (see ``metrics._METRICS``); the first one
    # is the protocol's primary metric.
    metrics: tuple
    unit: str  # "all" | "window" | "cell"
    missing: str  # "nonfinite" | "nan"
    history_nan: str  # "pairwise" | "collapse"
    short_history: str  # "lag1" | "undefined"
    invalid_forecast: str  # "nan" | "propagate"
    scaled_nonfinite: str  # "drop" | "propagate"
    ratio_eps: "float | None"
    zero_denominator: str  # "ieee" | "nan"


PROTOCOLS = {
    p.name: p
    for p in (
        Protocol(
            name="gluonts",
            label="gluonts (GIFT-Eval / BOOM)",
            metrics=(
                ("mase", "mase"),
                ("crps", "wql"),
                ("mae", "mae"),
                ("mse", "mse"),
                ("rmse", "rmse"),
                ("nd", "nd"),
                ("smape", "smape"),
                ("mape", "mape"),
            ),
            unit="all",
            missing="nonfinite",
            history_nan="pairwise",
            short_history="lag1",
            invalid_forecast="nan",
            scaled_nonfinite="drop",
            ratio_eps=None,
            zero_denominator="ieee",
        ),
        Protocol(
            name="fev",
            label="fev",
            metrics=(
                ("sql", "sql"),
                ("mase", "mase"),
                ("wql", "wql"),
                ("wape", "nd"),
            ),
            unit="window",
            missing="nan",
            history_nan="pairwise",
            short_history="undefined",
            invalid_forecast="nan",
            scaled_nonfinite="drop",
            ratio_eps=1.0,
            zero_denominator="ieee",
        ),
        Protocol(
            name="time",
            label="TIME",
            metrics=(
                ("mase", "mase"),
                ("crps", "wql"),
                ("mae", "mae"),
                ("mse", "mse"),
                ("rmse", "rmse"),
                ("mape", "mape"),
                ("smape", "smape"),
                ("nd", "nd"),
            ),
            unit="cell",
            missing="nan",
            history_nan="collapse",
            short_history="undefined",
            invalid_forecast="propagate",
            scaled_nonfinite="propagate",
            ratio_eps=None,
            zero_denominator="nan",
        ),
    )
}


def protocol_metric_names(protocol: str) -> "tuple[str, ...]":
    """Registered metric names of ``protocol``, primary metric first."""
    return tuple(f"{protocol}_{name}" for name, _ in PROTOCOLS[protocol].metrics)


# ---------------------------------------------------------------------------
# Seasonality — gluonts 0.15.1 ``get_seasonality``, used by GIFT-Eval, BOOM
# and TIME for the MASE lag. gluonts isn't a dependency here, and pandas 3
# no longer parses legacy aliases ("5T", "H", "M", "Q"), so this is a port
# of ``get_seasonality`` + ``norm_freq_str`` on top of pandas 2.2+ offset
# names. It differs from ``forecasting_constants.from_pandas``: D, W → 1.
# ---------------------------------------------------------------------------
_GLUONTS_SEASONALITIES = {
    "S": 3600, "s": 3600,
    "T": 1440, "min": 1440,
    "H": 24, "h": 24,
    "D": 1,
    "W": 1,
    "M": 12, "ME": 12,
    "B": 5,
    "Q": 4, "QE": 4,
}  # fmt: skip

# "<multiple><unit>[-<anchor>]", e.g. "15T", "W-SUN", "QS-OCT".
_FREQ_RE = re.compile(r"^(\d*)([A-Za-z]+)(?:-\w+)?$")

# Legacy / alternative spellings → the pandas >= 2.2 ``offset.name`` base.
_PANDAS_OFFSET_NAME = {
    "T": "min", "H": "h", "S": "s", "L": "ms", "U": "us", "N": "ns",
    "M": "ME", "Q": "QE", "Y": "YE", "A": "YE",
    "BM": "BME", "BQ": "BQE", "BY": "BYE", "BA": "BYE",
    "AS": "YS", "BAS": "BYS",
}  # fmt: skip


def gluonts_seasonality(freq: str) -> int:
    """``gluonts.time_feature.get_seasonality(freq)`` (gluonts 0.15.1).

    The base seasonality of the frequency's unit is divided by its
    multiple ("15T" → 1440 // 15 = 96). If the multiple doesn't divide
    it, or the unit is not in gluonts' table (e.g. yearly), it is 1.
    """
    m = _FREQ_RE.match(freq)
    if not m:
        raise ValueError(f"Cannot parse frequency {freq!r}.")
    n = int(m.group(1)) if m.group(1) else 1
    name = _PANDAS_OFFSET_NAME.get(m.group(2), m.group(2))
    # norm_freq_str: the anchor is already dropped ("W-SUN" → "W"); map
    # start-anchored units to their end-anchored twin ("MS" → "ME").
    if len(name) >= 2 and name.endswith("S"):
        name = name[:-1] + "E"
    seasonality, remainder = divmod(_GLUONTS_SEASONALITIES.get(name, 1), n)
    return 1 if remainder else seasonality
