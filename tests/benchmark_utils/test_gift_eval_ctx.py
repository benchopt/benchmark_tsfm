"""The GIFT-Eval-CTX effects as text and as Chronos-3 statements."""

import json

import numpy as np

from benchmark_utils.gift_eval_ctx import (
    chronos3_statements,
    effects_text,
    parse_effects,
)

# Range 100 from 0, so levels in percent are values. Last value and recent level
# 50, within twice the standard deviation (about 27): no percentage of it.
HISTORY = np.concatenate([np.linspace(0.0, 100.0, 88), np.full(12, 50.0)])


def micro(family, subtype, direction, start, end, intensity):
    return dict(
        family=family,
        subtype=subtype,
        direction=direction,
        start=start,
        end=end,
        intensity=intensity,
    )


def statements(level_range=None, effects=(), history=HISTORY, horizon=48):
    macro = {"trend": [], "seasonality": None, "level_range": level_range}
    return chronos3_statements(
        {"macro": macro, "micro": list(effects)}, history, horizon
    )


def test_text_round_trip():
    macro = json.dumps({"trend": [], "seasonality": None, "level_range": [10, 150]})
    events = json.dumps([micro("mean_shift", None, "up", 3, 9, 120.0)])
    text = effects_text(macro, events, HISTORY)
    assert "raw-value range [10, 150]" in text
    assert parse_effects(text) == {
        "macro": json.loads(macro),
        "micro": json.loads(events),
    }
    assert "micro" not in parse_effects(effects_text(macro, events, HISTORY, "macro"))
    assert parse_effects("Gasoline prices rose to $3.19.") is None


def test_level_range_gives_a_floor_and_a_ceiling():
    floor, ceiling = statements([80.0, 130.0])
    assert floor == dict(
        sentence="a hard floor holds future values inside the observed range, "
        "at a level about 80.",
        type="censor",
        floor=80.0,
    )
    assert ceiling == dict(
        sentence="the series is capped above the highest value seen so far, by up "
        "to 0.30 of the context range above it.",
        type="censor",
        ceiling=130.0,
    )
    # A level within twice the standard deviation is a share of the range.
    floor, ceiling = statements([10.0, 45.0])
    assert floor["sentence"].endswith(
        "at a level about 0.10 of the context range above the observed minimum."
    )
    assert ceiling["sentence"].endswith(
        "at a level about 0.45 of the context range above the observed minimum."
    )
    # A bound more than half a range beyond the history has no form.
    assert [s["type"] for s in statements([-80.0, 170.0])] == []


def test_micro_effects():
    shift, impulse, sustained, short = statements(
        effects=[
            micro("mean_shift", None, "up", 5, 30, 120.0),
            micro("excursion", "impulse", "down", 10, 14, 20.0),
            micro("excursion", "sustained", "up", 20, 30, 150.0),
            micro("excursion", "sustained", "down", 40, 43, 30.0),
        ]
    )
    assert shift == dict(
        sentence="a lasting positive level shift, occurring at 5 steps into the "
        "forecast window, settling at a new baseline going forward, taking the "
        "series to around 120.",
        type="level_shift",
        episodes=((5, 47),),
        value_hints=(120.0,),
    )
    assert impulse == dict(
        sentence="a one-off negative shock, at 12 steps into the forecast window, a "
        "one-step impulse, with its extreme about 0.30 of the context range below "
        "the current level.",
        type="jump",
        episodes=((12, 12),),
        value_hints=(),
    )
    # From the step after its start to its recovery, sized from the last value.
    assert sustained == dict(
        sentence="a temporary positive level shift, occurring at 21 steps into the "
        "forecast window, returning to the previous baseline 30 steps into the "
        "forecast window, with a height about 100.",
        type="level_shift",
        episodes=((21, 29),),
        value_hints=(150.0,),
    )
    assert short["sentence"] == (
        "a one-off negative shock, at 41 steps into the forecast window, decaying "
        "linearly over 3 steps, with its extreme about 0.20 of the context range "
        "below the current level."
    )
    assert short["episodes"] == ((41, 43),)


def test_what_has_no_form_is_left_out():
    left_out = [
        micro("excursion", "recurrent", "up", 0, 40, 90.0),
        micro("seasonal_change", "amplitude", "increase", 0, 47, 30.0),
        micro("excursion", "impulse", "up", 60, 70, 150.0),  # after the horizon
        micro("excursion", "sustained", "up", 5, 20, 10.0),  # below the last value
        micro("mean_shift", None, "up", 5, 9, 50.5),  # too close to the last value
    ]
    assert statements(effects=left_out) == []
    # A flat or nearly unobserved history has no range to read the levels on.
    assert statements([0.0, 100.0], history=np.full(50, 3.0)) == []
    assert statements([0.0, 100.0], history=np.array([1.0, np.nan, 2.0])) == []


def test_single_step_and_percent_forms():
    # A level far above the spread of the history is written in its units.
    history = 1000.0 + np.tile([0.0, 10.0], 50)
    floor, ceiling, shock = statements(
        [-40.0, 50.0], [micro("excursion", "impulse", "up", 0, 2, 300.0)], history
    )
    assert floor["sentence"] == (
        "the series is floored below the lowest value seen so far, by up to 0.40 "
        "of the context range below it."
    )
    assert floor["floor"] == 996.0
    assert ceiling["sentence"].endswith("at a level about 1005.")
    assert shock["sentence"] == (
        "a one-off positive shock, at 1 step into the forecast window, a one-step "
        "impulse, with its extreme at about 1030."
    )
    # A level within the spread, beside a recent level above it: a percentage.
    history = np.linspace(0.0, 1000.0, 100)  # std about 290, recent level 944
    floor = statements([20.0, 300.0], history=history)[0]
    assert floor["sentence"] == (
        "a hard floor holds future values inside the observed range, at a level "
        "about 79% below its recent level."
    )
