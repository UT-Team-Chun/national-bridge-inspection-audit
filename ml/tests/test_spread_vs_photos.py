import numpy as np

from cgm_ml.eval.spread_vs_photos import (
    baseline,
    bridge_facts,
    fit_offset_logit,
    fit_slope,
    spread,
)


def test_baseline_smoothed_rates() -> None:
    y = np.array([1, 0, 0, 1])
    p = baseline(["t", "t", "t", "u"], ["b", "b", "b", "c"], y)
    assert np.allclose(p[:3], (1 + 1) / (3 + 2))
    assert np.isclose(p[3], (1 + 1) / (1 + 2))


def test_slope_recovers_a_known_effect() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(-1.0 + 2.0 * x)))).astype(int)
    assert abs(fit_slope(y, np.full(4000, -1.0), x) - 2.0) < 0.2


def test_spread_shrinks_when_photos_explain_sites() -> None:
    # sites differ only through how much their damages visibly changed
    rng = np.random.default_rng(1)
    rows, delta = [], []
    for s in range(40):
        level = rng.normal(0, 1.0)
        for _ in range(60):
            d = level + rng.normal(0, 0.3)
            worse = rng.random() < 1 / (1 + np.exp(-(-1.5 + 1.5 * d)))
            rows.append(
                {
                    "change": "worse" if worse else "same",
                    "unit": f"u{s}",
                    "office": f"o{s % 4}",
                    "damage_type": "t",
                    "g0": "b",
                }
            )
            delta.append(d)
    out = spread(rows, np.array(delta))
    assert out["records_only"]["tau"] > 0.8
    assert out["with_visible_change"]["tau"] < 0.5 * out["records_only"]["tau"]


def test_bridge_facts_columns_and_missing_age() -> None:
    rows = [{"bridge_age": 30, "salt_zone": "A", "bridge_kind": "steel", "emergency_route": None},
            {"bridge_age": None, "salt_zone": "B", "bridge_kind": "steel", "emergency_route": None},
            {"bridge_age": 50, "salt_zone": "A", "bridge_kind": "pc", "emergency_route": None}]  # fmt: skip
    x, names = bridge_facts(rows)
    assert names == ["age_per_decade", "age_missing", "salt_zone=B", "bridge_kind=steel"]
    assert np.allclose(x[:, 0], [-1.0, 0.0, 1.0])
    assert np.allclose(x[:, 1], [0, 1, 0])
    assert bridge_facts([{"change": "same"}]) is None


def test_offset_logit_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(2)
    x = np.column_stack([rng.normal(size=6000), rng.random(6000) < 0.3]).astype(float)
    offset = np.full(6000, -1.0)
    y = (rng.random(6000) < 1 / (1 + np.exp(-(offset + x @ np.array([1.0, -0.8]))))).astype(int)
    assert np.allclose(fit_offset_logit(y, offset, x), [1.0, -0.8], atol=0.15)


def test_spread_shrinks_when_bridge_facts_explain_sites() -> None:
    # sites differ only through their bridges' age; the photographs show nothing
    rng = np.random.default_rng(3)
    rows, delta = [], []
    for s in range(40):
        age = float(rng.integers(10, 70))
        for _ in range(60):
            worse = rng.random() < 1 / (1 + np.exp(-(-1.5 + 0.06 * (age - 40))))
            rows.append({"change": "worse" if worse else "same", "unit": f"u{s}",
                         "office": f"o{s % 4}", "damage_type": "t", "g0": "b",
                         "bridge_age": age, "salt_zone": None, "bridge_kind": None})  # fmt: skip
            delta.append(rng.normal(0, 0.3))
    out = spread(rows, np.array(delta), facts=True)
    assert out["bridge_facts"]["columns"] == ["age_per_decade"]
    assert out["with_bridge_facts"]["tau"] < 0.6 * out["records_only"]["tau"]
    assert "with_both" in out
    assert "with_both" not in spread(rows, np.array(delta))
