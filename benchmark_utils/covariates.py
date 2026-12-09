"""Covariates payload passed to forecasting adapters.

Each field is either ``None`` (that covariate kind is absent for every
series) or a sequence with one entry per series. Datasets without
covariates just pass ``Covariates()`` (all fields ``None``).
"""

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def labelled_text(fields: Mapping[str, str]) -> str:
    """A text of several named fields, each under its ``[name]`` heading.

    Empty fields keep their heading, so every text of a dataset names the
    same fields. :func:`text_fields` reads it back.
    """
    return "\n\n".join(f"[{name}]\n{text.strip()}" for name, text in fields.items())


_HEADING = re.compile(r"^\[([A-Za-z_][A-Za-z0-9_ ]*)\]$", re.MULTILINE)


def text_fields(text: str) -> dict[str, str]:
    """The named fields of a :func:`labelled_text`; any other text is the one
    field ``"text"``."""
    parts = _HEADING.split(text)
    if len(parts) < 3 or parts[0].strip():
        return {"text": text}
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}


@dataclass(frozen=True)
class TextContext:
    """Dated texts about one series, in the order they become known.

    Parameters
    ----------
    available_from
        Sorted array of shape (n_texts,): for each text, the first cutoff at
        which a forecaster may read it, as a timestep index of the series.
    texts
        The ``n_texts`` strings.
    timestamps
        ``None``, or the datetime64 array of shape (time,) of the steps of the
        series, for the solvers that read a text against the calendar.
    """

    available_from: np.ndarray
    texts: Sequence[str]
    timestamps: np.ndarray | None = None

    def __post_init__(self):
        if len(self.available_from) != len(self.texts):
            raise ValueError("available_from and texts must have the same length")
        if np.any(np.diff(self.available_from) < 0):
            raise ValueError("available_from must be sorted")

    def __len__(self) -> int:
        return len(self.texts)

    def until(self, cutoff: int) -> "TextContext":
        """The texts known when forecasting from ``cutoff``."""
        n = int(np.searchsorted(self.available_from, cutoff, side="right"))
        return TextContext(
            self.available_from[:n], list(self.texts[:n]), self.timestamps
        )


@dataclass(frozen=True)
class Covariates:
    """Per-series covariates aligned with the ``x`` sequence in ``predict``.

    Each field is either ``None`` (absent for every series) or a sequence
    whose length equals ``len(x)`` — one entry per series. The per-series
    element shapes are listed below; see the forecasting predict() contract
    in :mod:`benchmark_utils.adapters.base`.

    Parameters
    ----------
    static_covars
        ``None``, or a length-``len(x)`` sequence of arrays of shape (channels,)
    hist_covars
        ``None``, or a length-``len(x)`` sequence of arrays of shape
        (time, channels). Past-only covariates, unknown over the horizon.
    future_covars
        ``None``, or a length-``len(x)`` sequence of arrays of shape
        (time, channels). Known covariates, given over the history and the
        horizon.
    hist_categorical, future_categorical
        ``None``, or a boolean array of shape (channels,), shared by all
        series: which channels of ``hist_covars`` / ``future_covars`` hold
        integer category codes.
    text
        ``None``, or a length-``len(x)`` sequence of :class:`TextContext`:
        the dated texts of each series. A window only gets the texts known
        at its cutoff.
    """

    static_covars: Sequence[np.ndarray] | None = None
    hist_covars: Sequence[np.ndarray] | None = None
    future_covars: Sequence[np.ndarray] | None = None
    hist_categorical: np.ndarray | None = None
    future_categorical: np.ndarray | None = None
    text: Sequence[TextContext] | None = None

    def _per_series(self):
        return (self.static_covars, self.hist_covars, self.future_covars, self.text)

    def __post_init__(self):
        # Every provided (non-None) field must cover the same set of series.
        lengths = {len(f) for f in self._per_series() if f is not None}
        if len(lengths) > 1:
            raise ValueError(
                "All provided covariate sequences must have the same length"
            )

    def __len__(self) -> int:
        """Number of series covered (0 if no covariates are present)."""
        for f in self._per_series():
            if f is not None:
                return len(f)
        return 0

    def select(self, series_idx: Sequence[int]) -> "Covariates":
        """Covariates of the series at ``series_idx``, in that order."""
        static, hist, future, text = (
            None if f is None else [f[i] for i in series_idx]
            for f in self._per_series()
        )
        return Covariates(
            static_covars=static,
            hist_covars=hist,
            future_covars=future,
            hist_categorical=self.hist_categorical,
            future_categorical=self.future_categorical,
            text=text,
        )

    def slice(self, series_idx: int, cutoff: int, horizon: int) -> "Covariates":
        """Covariates for a single ``(series, cutoff)`` window.

        Selects series ``series_idx`` and slices its time axis: the past-only
        covariates up to ``cutoff``, the known ones up to ``cutoff + horizon``,
        and the texts known at ``cutoff``.
        """
        return Covariates(
            static_covars=None
            if self.static_covars is None
            else [self.static_covars[series_idx]],
            hist_covars=None
            if self.hist_covars is None
            else [self.hist_covars[series_idx][:cutoff]],
            future_covars=None
            if self.future_covars is None
            else [self.future_covars[series_idx][: cutoff + horizon]],
            hist_categorical=self.hist_categorical,
            future_categorical=self.future_categorical,
            text=None if self.text is None else [self.text[series_idx].until(cutoff)],
        )
