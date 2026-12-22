"""Forecasting the next grade from the previous inspection: populations, nested models, intervals."""

from typing import Any

import numpy as np

from cgm_ml.eval.forecast import can_worsen, cross_validate, evaluate, outcome


def _damage(i: int, g0: str, worse: bool, damage_type: str = "腐食") -> dict[str, Any]:
    return {
        "unit": f"u{i % 40}", "damage_type": damage_type, "member_class": "主桁・主構",
        "material": "鋼", "office": "01", "salt_zone": None, "bridge_kind": None,
        "emergency_route": None, "diagnosis": "Ⅱ", "bridge_age": 30 + i % 20,
        "years_between_photos": 5.0, "g0": g0, "g1": "d" if worse else g0,
        "change": "worse" if worse else "same", "severe0": g0 in ("d", "e"),
        "severe1": worse or g0 in ("d", "e"),
        "previous": [{"image_hash": f"p{i}"}], "current": [{"record_id": f"c{i}"}],
    }  # fmt: skip


def test_population() -> None:
    assert can_worsen({"damage_type": "腐食", "g0": "c"})
    assert not can_worsen({"damage_type": "腐食", "g0": "e"})  # the top of its scale
    assert not can_worsen({"damage_type": "腐食", "g0": "a"})  # a new damage
    assert not can_worsen({"damage_type": "うき", "g0": "e"})
    row = _damage(0, "d", True)
    assert outcome(row, "worse") == 1 and outcome(row, "to_severe") is None  # severe before


def test_the_photograph_model_finds_a_signal_the_records_lack() -> None:
    rng = np.random.default_rng(0)
    n = 1200
    worse = rng.random(n) < 0.15
    rows = [_damage(i, "c", bool(w)) for i, w in enumerate(worse)]
    feats = {}
    for i, w in enumerate(worse):
        e = rng.normal(size=16)
        e[0] += 2.0 * w  # the previous photograph shows what is coming
        feats[f"prev:p{i}"] = e
        feats[f"cur:c{i}"] = rng.normal(size=16)
    y = worse.astype(float)
    preds = cross_validate(rows, y, feats, k=5, components=4)
    report = evaluate(rows, y, preds, n_boot=200)
    auroc = {m: v["auroc"]["estimate"] for m, v in report["models"].items()}
    assert auroc["records"] < 0.6  # the records hold no signal here
    assert auroc["records+photo"] > 0.75
    diff = report["differences"]["records+photo - records"]["auroc"]
    assert diff["low"] > 0
    assert report["n"] == n and report["units"] == 40


def test_the_photograph_beyond_the_state_the_rater_reads() -> None:
    rng = np.random.default_rng(1)
    n = 1500
    state = rng.random(n)  # what a rater reads off the previous photograph
    hidden = rng.normal(size=n)  # what else the photograph shows
    logit = -2.5 + 2.0 * state + 1.5 * hidden
    worse = rng.random(n) < 1 / (1 + np.exp(-logit))
    rows = [_damage(i, "c", bool(w)) for i, w in enumerate(worse)]
    feats = {}
    for i in range(n):
        e = rng.normal(size=16)
        e[0] += hidden[i]
        feats[f"prev:p{i}"] = e
        feats[f"cur:c{i}"] = rng.normal(size=16)
    y = worse.astype(float)
    preds = cross_validate(rows, y, feats, k=5, components=4, state=state)
    report = evaluate(rows, y, preds, n_boot=200)
    auroc = {m: v["auroc"]["estimate"] for m, v in report["models"].items()}
    assert auroc["records+state"] > auroc["records"] + 0.05
    assert auroc["records+state+photo"] > auroc["records+state"] + 0.05
    diff = report["differences"]["records+state+photo - records+state"]["log_loss"]
    assert diff["high"] < 0
