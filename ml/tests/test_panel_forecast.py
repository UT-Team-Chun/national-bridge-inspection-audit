"""S7: forecasting the next inspection's element record, against a transition table."""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.panel_forecast import (
    TransitionTable,
    add_climate,
    add_context,
    add_position,
    calibration_intercept,
    cross_validate,
    element_parts,
    evaluate,
    logistic_2p,
    main,
    oracle_intercepts,
    outcome,
    random_intercept_sd,
    within_auroc,
)

NAMES = {"01": "腐食", "05": "防食機能の劣化", "06": "ひびわれ", "07": "剥離・鉄筋露出"}


def _state(grade: str, source: str = "row") -> dict[str, Any]:
    return {"grade": grade, "factor_a": None, "factor_b": None, "measured": None,
            "unit": None, "source": source}  # fmt: skip


def _row(bridge: str, unit: str, element: str, code: str, g0: str, g1: str | None,
         role: str = "fit", office: str = "01") -> dict[str, Any]:  # fmt: skip
    return {"bridge": bridge, "unit": unit, "role": role, "office": office, "span": 1,
            "span_division": 0, "member_code": "Mg", "element": element, "damage_code": code,
            "damage_type": NAMES[code], "work_type": "S", "material": "S",
            "previous": _state(g0), "current": _state(g1) if g1 else None, "key_coverage": 1.0,
            "years_between": 5.0, "bridge_age": 40, "salt_zone": None, "bridge_kind": None,
            "emergency_route": None}  # fmt: skip


def _world(n_units: int = 30, seed: int = 0, role: str = "fit") -> list[dict[str, Any]]:
    """New damage is likely where another type on the element was damaged before."""
    rng = random.Random(seed)
    rows = []
    for u in range(n_units):
        for e in range(6):
            damaged = rng.random() < 0.4
            for code in NAMES:
                if damaged and code == "06":
                    g0, g1 = "c", rng.choice(["c", "c", "d"])
                else:
                    g0 = "a"
                    g1 = "c" if rng.random() < (0.45 if damaged else 0.03) else "a"
                rows.append(_row(f"B{u}", f"u{u}", f"01{e + 1:02d}", code, g0, g1, role,
                                 office=f"{u % 6:02d}"))  # fmt: skip
    return rows


def test_outcomes() -> None:
    assert outcome(_row("B", "u", "1", "01", "a", "c"), "new") == 1
    assert outcome(_row("B", "u", "1", "01", "a", "a"), "new") == 0
    assert outcome(_row("B", "u", "1", "01", "c", "e"), "new") is None
    assert outcome(_row("B", "u", "1", "01", "c", "e"), "worse") == 1
    assert outcome(_row("B", "u", "1", "01", "c", "c"), "worse") == 0
    assert outcome(_row("B", "u", "1", "01", "e", "e"), "worse") is None  # cannot worsen
    assert outcome(_row("B", "u", "1", "01", "a", None), "new") is None  # absent in 2024
    na = _row("B", "u", "1", "01", "a", "a")
    na["current"]["grade"] = "NA"
    assert outcome(na, "new") is None


def test_transition_table_shrinks_toward_coarser_rates() -> None:
    rows = [_row("B", "u", "1", "01", "a", "c"), _row("B", "u", "2", "01", "a", "a")]
    table = TransitionTable().fit(rows, np.array([1, 0]))
    seen = table.predict([rows[0]])[0]
    other_member = dict(rows[0], member_code="Cr")
    other_type = dict(rows[0], damage_code="06")
    assert table.predict([other_member])[0] == table.predict([other_type])[0] == 0.5  # overall
    assert seen == 0.5  # both rows share the key: 1 of 2


def test_context_uses_the_element_s_other_types_only() -> None:
    rows = [_row("B", "u", "1", "06", "c", "c"), _row("B", "u", "1", "01", "a", "c"),
            _row("B", "u", "2", "01", "a", "a")]  # fmt: skip
    add_context(rows)
    assert rows[1]["context"]["el_damaged"] == 1  # the crack on element 1
    assert rows[0]["context"]["el_damaged"] == 0  # its own grade is not context
    assert rows[2]["context"]["el_damaged"] == 0
    assert abs(rows[0]["context"]["br_share"] - 1 / 3) < 1e-9  # noqa: PLR2004


def test_position_reads_the_grid_and_the_earlier_neighbours() -> None:
    assert element_parts("0203") == (2, 3) and element_parts("12") is None
    rows = [
        _row("B", "u", "0101", "01", "c", "c"),  # corner, corroded before
        _row("B", "u", "0102", "01", "a", "c"),  # its neighbour along the second half
        _row("B", "u", "0102", "06", "b", "b"),
        _row("B", "u", "0103", "01", "a", "a"),  # other end of the second half
        _row("B", "u", "0201", "01", "a", None),  # neighbour of 0101 along the first half
        _row("B", "u", "0909", "01", "a", "a"),  # stands alone
        _row("B", "u", "A1", "01", "a", "a"),  # not a four-digit number
    ]
    add_position(rows)
    p = rows[1]["position"]
    assert p["nb_found"] == 2 and p["nb_same_damaged"] == 1  # noqa: PLR2004 - 0101 and 0103
    assert p["nb_same_worst"] > 0 and p["nb_any_damaged"] == 1
    assert p["pos_b_edge"] == 0.0 and p["pos_a_edge"] == 1.0  # the first half is 01 (its minimum)
    corner = rows[0]["position"]
    assert corner["nb_found"] == 2 and corner["nb_same_damaged"] == 0  # noqa: PLR2004
    assert corner["nb_any_damaged"] == 1  # the crack on 0102
    assert rows[5]["position"]["nb_found"] == 0
    assert np.isnan(rows[6]["position"]["pos_a_rel"])


def test_calibration_fits_match_a_logistic_regression() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, 4000)
    y = (rng.random(4000) < expit(-0.7 + 0.6 * x)).astype(np.int64)
    a, b = logistic_2p(x, y)
    ref = LogisticRegression(C=1e9, max_iter=2000).fit(x.reshape(-1, 1), y)
    assert abs(a - ref.intercept_[0]) < 1e-3 and abs(b - ref.coef_[0][0]) < 1e-3  # noqa: PLR2004
    p = expit(x)  # predictions too extreme and too high on average
    assert calibration_intercept(y, p) < 0
    # far from calibrated (rare outcome, predictions near 1): still the maximum-likelihood fit
    far = rng.normal(6, 1.0, 4000)
    rare = (rng.random(4000) < expit(-4 + 0.3 * (far - 6))).astype(np.int64)
    a, b = logistic_2p(far, rare)
    ref = LogisticRegression(C=1e9, max_iter=5000).fit(far.reshape(-1, 1), rare)
    assert abs(b - ref.coef_[0][0]) < 1e-3 and abs(a - ref.intercept_[0]) < 1e-2  # noqa: PLR2004
    assert np.isfinite(calibration_intercept(rare, expit(far)))
    assert np.isnan(logistic_2p(np.zeros(10), np.array([0, 1] * 5))[0])


def _grouped(tau: float, seed: int = 1) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    groups = [f"g{g}" for g in range(60) for _ in range(200)]
    shift = rng.normal(0, tau, 60).repeat(200)
    offset = -1.5 + 0.8 * rng.normal(0, 1, len(groups))
    y = (rng.random(len(groups)) < expit(offset + shift)).astype(np.int64)
    return y, expit(offset), groups


def test_random_intercept_sd_recovers_the_spread_between_groups() -> None:
    y, p, groups = _grouped(0.8)
    fit = random_intercept_sd(y, p, groups)
    assert 0.6 < fit["tau"] < 1.0 and fit["low"] < 0.8 < fit["high"]  # noqa: PLR2004
    y0, p0, groups0 = _grouped(0.0)
    assert random_intercept_sd(y0, p0, groups0)["low"] == 0.0


def test_random_intercept_sd_with_few_large_groups() -> None:
    """Ten offices of thousands of keys: the estimate and an honest interval (not a sliver)."""
    rng = np.random.default_rng(5)
    n, groups = 4000, 10
    codes = np.repeat(np.arange(groups), n)
    shift = np.array([-0.42, -0.25, -0.18, -0.05, 0.0, 0.07, 0.12, 0.2, 0.31, 0.45])  # SD 0.28
    offset = -3.0 + 0.7 * rng.normal(0, 1, n * groups)
    y = (rng.random(n * groups) < expit(offset + shift[codes])).astype(np.int64)
    fit = random_intercept_sd(y, expit(offset), [f"o{c}" for c in codes])
    assert 0.15 < fit["tau"] < 0.45  # noqa: PLR2004
    assert fit["low"] < 0.28 < fit["high"] and fit["high"] - fit["low"] > 0.15  # noqa: PLR2004


def test_oracle_intercepts_and_within_group_auroc() -> None:
    y, p, groups = _grouped(1.0)
    shifted = oracle_intercepts(y, p, groups)
    loss = lambda q: -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))  # noqa: E731
    assert loss(shifted) < loss(p)
    inside = within_auroc(y, p, groups)
    assert inside["groups"] > 30 and 0.6 < inside["mean"] < 0.85  # noqa: PLR2004


def test_context_model_beats_the_table_where_context_matters() -> None:
    rows = _world()
    add_context(rows)
    part = [r for r in rows if outcome(r, "new") is not None]
    y = np.array([outcome(r, "new") for r in part], dtype=np.int64)
    preds = cross_validate(part, y, k=3, seed=0)
    report = evaluate(part, y, preds, n_boot=20, seed=0)
    table, context = report["models"]["table"], report["models"]["context"]
    assert context["auroc"]["estimate"] > table["auroc"]["estimate"] + 0.1
    assert report["differences"]["context_minus_table"]["auroc"]["low"] > 0
    marks = report["pass_marks"]["context_minus_table"]
    assert marks["auroc_gain_met"] and set(marks) >= {"log_loss_reduction", "slope_in_range"}


def test_recalibrated_and_office_held_out_models_predict_every_key() -> None:
    rows = _world(36, seed=4)
    add_context(rows)
    add_position(rows)
    part = [r for r in rows if outcome(r, "new") is not None]
    y = np.array([outcome(r, "new") for r in part], dtype=np.int64)
    models = ("table", "table_recal", "physical_recal")
    preds = cross_validate(part, y, k=3, seed=0, models=models, group="office", inner=2)
    assert set(preds) == set(models)
    for p in preds.values():
        assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    assert not np.allclose(preds["table"], preds["table_recal"])
    report = evaluate(part, y, preds, n_boot=10, compare=[("physical_recal", "table_recal")],
                      group="office")  # fmt: skip
    assert report["groups"] == 6 and "physical_recal_minus_table_recal" in report["differences"]  # noqa: PLR2004


def test_cli_reads_fit_unless_confirmatory(tmp_path: Path) -> None:
    panel = tmp_path / "elements.jsonl.gz"
    write_jsonl_gz(panel, _world(12, seed=1) + _world(12, seed=2, role="confirm"))
    out = tmp_path / "out"
    main(["--panel", str(panel), "--out", str(out), "--outcomes", "new", "--folds", "3",
          "--n-boot", "10"])  # fmt: skip
    report = json.loads((out / "panel_forecast.json").read_text(encoding="utf-8"))
    assert report["roles"] == ["fit"] and report["outcomes"]["new"]["units"] == 12  # noqa: PLR2004
    main(["--panel", str(panel), "--out", str(out), "--outcomes", "new", "--folds", "3",
          "--n-boot", "10", "--confirmatory", "--models", "table", "physical",
          "--compare", "physical:table", "--heterogeneity", "table", "--name", "v2.json"])  # fmt: skip
    report = json.loads((out / "v2.json").read_text(encoding="utf-8"))
    assert report["roles"] == ["confirm"] and report["models"] == ["table", "physical"]
    block = report["outcomes"]["new"]["heterogeneity"]["table"]
    assert set(block) == {"random_intercept_unit", "random_intercept_office",
                          "random_intercept_unit_within_office",
                          "within_unit_auroc", "oracle_unit_intercepts"}  # fmt: skip


def test_train_on_fit_predicts_confirm_keys_without_reading_their_outcomes(tmp_path: Path) -> None:
    fit, conf = _world(12, seed=1), _world(12, seed=2, role="confirm")
    for i, r in enumerate(fit + conf):
        r["damage"] = f"d{i}"
    for r in conf:
        r["unit"] = "c" + r["unit"]
    panel = tmp_path / "elements.jsonl.gz"
    write_jsonl_gz(panel, fit + conf)
    out, pred = tmp_path / "out", tmp_path / "pred"
    main(["--panel", str(panel), "--out", str(out), "--outcomes", "new", "--confirmatory",
          "--train-on-fit", "--predictions", str(pred), "--models", "table", "table_recal",
          "--name", "t.json"])  # fmt: skip
    first = np.load(pred / "new_unit.npz")
    assert first["roles"].tolist() == ["confirm"] and first["trained_on"].tolist() == ["fit"]
    assert len(first["damage"]) == sum(outcome(r, "new") is not None for r in conf)
    for r in conf:  # confirm outcomes scrambled: the predictions must not change
        r["current"]["grade"] = "a" if r["current"] and r["current"]["grade"] != "a" else "c"
    write_jsonl_gz(panel, fit + conf)
    main(["--panel", str(panel), "--out", str(out), "--outcomes", "new", "--confirmatory",
          "--train-on-fit", "--predictions", str(pred), "--models", "table", "table_recal",
          "--name", "t.json"])  # fmt: skip
    second = np.load(pred / "new_unit.npz")
    assert np.allclose(first["pred_table"], second["pred_table"])
    assert np.allclose(first["pred_table_recal"], second["pred_table_recal"])
    main(["--panel", str(panel), "--out", str(out), "--outcomes", "new", "--confirmatory",
          "--train-on-fit", "--omit-outcomes", "--predictions", str(tmp_path / "blind"),
          "--models", "table", "--name", "t.json"])  # fmt: skip
    blind = np.load(tmp_path / "blind" / "new_unit.npz")
    assert "y" not in blind.files and np.allclose(blind["pred_table"], first["pred_table"])


def test_climate_columns_reach_the_climate_model(tmp_path: Path) -> None:
    rows = _world(24, seed=6)
    for i, r in enumerate(rows):
        r["damage"] = f"d{i}"
    table = tmp_path / "climate.jsonl.gz"
    write_jsonl_gz(table, [{"bridge": f"B{u}", "temp_mean": 10.0 + u, "temp_jan_min": -2.0,
                            "precip": 1500.0, "snow_depth_max": float(u % 3)} for u in range(24)])  # fmt: skip
    assert add_climate(rows, table) == len(rows)
    add_context(rows)
    add_position(rows)
    part = [r for r in rows if outcome(r, "new") is not None]
    y = np.array([outcome(r, "new") for r in part], dtype=np.int64)
    preds = cross_validate(part, y, k=3, seed=0, models=("physical", "physical_climate"))
    assert np.isfinite(preds["physical_climate"]).all()
    assert not np.allclose(preds["physical"], preds["physical_climate"])
