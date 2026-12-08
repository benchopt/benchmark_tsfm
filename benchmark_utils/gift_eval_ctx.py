"""The structured effects of GIFT-Eval-CTX: as a text, and as the statements a
Chronos-3 text checkpoint reads.

GIFT-Eval-CTX describes the future of an instance with ``macro`` (trend
segments, seasonality, range of levels) and ``micro`` effects (excursions,
mean shifts, seasonal changes), levels in percent of the range of the history.
:func:`effects_text` writes them as the reference prompt does and
:func:`parse_effects` reads them back.

:func:`chronos3_statements` turns them by rule, without an LLM, into the
sentence forms of ``chronos.chronos3.text`` (version 1 of its prompts): what
its ``Translator`` would write for a text that states these effects. Only the
effects with a licensed form and a number to fill it are stated:

- the range of levels: a floor and a ceiling over the whole window, which also
  clip the forecast;
- a mean shift: a lasting level shift to its settled level;
- an impulse: a one-off shock with its extreme, at the middle of its interval;
- a sustained excursion: a temporary level shift (a decaying shock below 4
  steps), sized from the last value to its extreme.

Trend segments (no size), recurrent excursions (no period) and seasonal
changes (no factor against the history) are left out. A quantity is written
in the units of the series when it is above twice the standard deviation of
the history, else as a percentage of the recent level, else as a share of the
range of the history, as the prompts ask.
"""

import json

import numpy as np

HEADER = "Structured effects (describing future behavior):\n"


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
    text = HEADER + json.dumps(effects, indent=2)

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


def parse_effects(text):
    """The ``{"macro": ..., "micro": ...}`` dict of an :func:`effects_text`, or
    None for any other text."""
    if not text.startswith(HEADER):
        return None
    effects, _ = json.JSONDecoder().raw_decode(text[len(HEADER) :])
    return effects


def _steps(n):
    return f"{n} step{'' if n == 1 else 's'}"


def _number(v):
    """Digits with four significant figures, no exponent."""
    return np.format_float_positional(
        float(f"{v:.4g}"), trim="-", fractional=False, precision=4
    )


def _percent(p):
    return f"{p:.0f}%" if p >= 10 else f"{p:.1f}%"


class _Frame:
    """The statistics of a history the quantities are written against."""

    def __init__(self, history):
        x = np.asarray(history, dtype=np.float64)
        x = x[np.isfinite(x)]
        self.ok = x.size >= 8 and np.ptp(x) > 0 and x.std() >= 1e-3
        if not self.ok:
            return
        self.min, self.max, self.range = x.min(), x.max(), np.ptp(x)
        self.std, self.last = x.std(), x[-1]
        self.recent = float(np.median(x[-max(8, x.size // 8) :]))

    def value(self, level):
        """A level in percent of the range of the history, in its units."""
        return self.min + level / 100 * self.range

    def use_abs(self, v):
        return abs(v) > 2 * self.std

    def percent(self, change):
        """``change`` in percent of the recent level, or None if not allowed."""
        if self.recent <= 2 * self.std:
            return None
        p = abs(change) / self.recent * 100
        return p if p >= 1 else None

    def level(self, v, abs_form, pct_form, rel_form, reference):
        """A level clause and whether it states the level in the series' units."""
        side = "above" if v >= reference else "below"
        if self.use_abs(v):
            return abs_form.format(v=_number(v)), True
        if (p := self.percent(v - self.recent)) is not None:
            side = "above" if v >= self.recent else "below"
            return pct_form.format(p=_percent(p), side=side), True
        r = abs(v - reference) / self.range
        if not 0.02 <= r < 10:
            return None, False
        return rel_form.format(r=f"{r:.2f}", side=side), False


def _bound(f, v, upper):
    """The whole-window ceiling (``upper``) or floor at ``v``."""
    key = "ceiling" if upper else "floor"
    if upper and v > f.max or not upper and v < f.min:
        r = (v - f.max if upper else f.min - v) / f.range
        if r > 0.5:
            return None
        head = (
            "the series is capped above the highest value seen so far, by up to "
            f"{r:.2f} of the context range above it."
            if upper
            else "the series is floored below the lowest value seen so far, by up "
            f"to {r:.2f} of the context range below it."
        )
        return dict(sentence=head, type="censor", **{key: float(v)})
    head = (
        "a hard ceiling caps future values inside the observed range"
        if upper
        else "a hard floor holds future values inside the observed range"
    )
    if f.use_abs(v):
        level = f", at a level about {_number(v)}"
    elif (p := f.percent(v - f.recent)) is not None:
        side = "above" if v >= f.recent else "below"
        level = f", at a level about {_percent(p)} {side} its recent level"
    else:
        p = (v - f.min) / f.range
        if p >= 0.5:
            r, side, extreme = abs(1 - p), "above" if p > 1 else "below", "maximum"
        else:
            r, side, extreme = abs(p), "below" if p < 0 else "above", "minimum"
        level = (
            f", at a level about {r:.2f} of the context range {side} the observed "
            f"{extreme}"
        )
    return dict(sentence=f"{head}{level}.", type="censor", **{key: float(v)})


def _micro(f, effect, horizon):
    """The statement of one micro effect, or None when no form states it."""
    family, subtype = effect.get("family"), effect.get("subtype")
    start, end = effect.get("start"), effect.get("end")
    intensity, direction = effect.get("intensity"), effect.get("direction")
    if None in (start, end, intensity) or direction not in ("up", "down"):
        return None
    start, end = max(0, int(start)), min(horizon - 1, int(end))
    if start > end:
        return None
    v, sign = f.value(intensity), "positive" if direction == "up" else "negative"

    if family == "mean_shift":
        quantity, stated = f.level(
            v,
            "taking the series to around {v}",
            "taking the series to about {p} {side} its recent level",
            "taking the series to about {r} of the context range {side} its current "
            "level",
            f.last,
        )
        if quantity is None:
            return None
        sentence = (
            f"a lasting {sign} level shift, occurring at {_steps(start)} into the "
            "forecast window, settling at a new baseline going forward, "
            f"{quantity}."
        )
        return dict(
            sentence=sentence,
            type="level_shift",
            episodes=((start, horizon - 1),),
            value_hints=(float(v),) if stated else (),
        )

    if family != "excursion" or subtype not in ("impulse", "sustained"):
        return None
    extreme, stated = f.level(
        v,
        "with its extreme at about {v}",
        "with its extreme about {p} {side} the recent level",
        "with its extreme about {r} of the context range {side} the current level",
        f.last,
    )
    # The interval starts one step before the excursion and ends at its recovery.
    first, back = min(start + 1, end), end
    if subtype == "sustained" and back - first >= 4:
        change = v - f.last
        if (change > 0) != (direction == "up"):
            return None
        if f.use_abs(change):
            size, stated = f"with a height about {_number(abs(change))}", True
        elif (p := f.percent(change)) is not None:
            size, stated = (
                f"with a height about {_percent(p)} of its recent level",
                True,
            )
        else:
            r = abs(change) / f.range
            if not 0.02 <= r < 10:
                return None
            size, stated = f"with a height about {r:.2f} of the context range", False
        sentence = (
            f"a temporary {sign} level shift, occurring at {_steps(first)} into the "
            "forecast window, returning to the previous baseline "
            f"{_steps(back)} into the forecast window, {size}."
        )
        return dict(
            sentence=sentence,
            type="level_shift",
            episodes=((first, back - 1),),
            value_hints=(float(v),) if stated else (),
        )
    if extreme is None:
        return None
    if subtype == "impulse":
        at, shape, last = (start + end) // 2, "a one-step impulse", (start + end) // 2
    else:
        duration = max(2, back - first + 1)
        at, shape = first, f"decaying linearly over {duration} steps"
        last = first + duration - 1
    sentence = (
        f"a one-off {sign} shock, at {_steps(at)} into the forecast window, "
        f"{shape}, {extreme}."
    )
    return dict(
        sentence=sentence,
        type="jump",
        episodes=((at, min(last, horizon - 1)),),
        value_hints=(float(v),) if stated else (),
    )


def chronos3_statements(effects, history, horizon):
    """The statements of ``chronos.chronos3.text`` for the effects of an instance.

    Parameters
    ----------
    effects : dict
        ``{"macro": ..., "micro": ...}``, the micro effects optional.
    history : np.ndarray (T,)
        The history the effects are normalized on, possibly with NaN.
    horizon : int
        The forecast horizon the effects describe.

    Returns
    -------
    list of dict
        The fields of one ``Statement`` each: ``sentence`` and ``type``, with
        ``episodes``, ``value_hints``, ``floor`` or ``ceiling`` where they apply.
        Empty for a flat or nearly unobserved history.
    """
    f = _Frame(history)
    if not f.ok:
        return []
    statements = []
    bounds = (effects.get("macro") or {}).get("level_range")
    if bounds is not None:
        low, high = (f.value(b) for b in bounds)
        statements += [_bound(f, low, upper=False), _bound(f, high, upper=True)]
    for effect in effects.get("micro") or []:
        statements.append(_micro(f, effect, horizon))
    return [s for s in statements if s is not None]
