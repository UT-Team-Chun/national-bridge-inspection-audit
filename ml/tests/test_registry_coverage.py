"""The registry's coverage sensitivity: missing outcomes filled, left-out forecasts described."""

from typing import Any

from cgm_ml.eval.registry_coverage import filled_rows, left_out

KEY = ("b", "1", "Mg", "0101", "腐食")
GONE = ("b", "1", "Mg", "0102", "腐食")
YEARS = (2019, 2024)


def _state(key_coverage: float) -> dict[str, Any]:
    return {"earlier_keys": {KEY, GONE}, "key_coverage": key_coverage, "grade": {KEY: "d"},
            "earlier_elements": {KEY[:4], GONE[:4]}, "element_coverage": 1.0,
            "elements": {KEY[:4]: {"graded": True, "worst": 2}}}  # fmt: skip


def _worse(element: str, p: float) -> dict[str, Any]:
    return {"outcome": "worse", "bridge": "b", "span": "1", "member_code": "Mg", "area": "東北",
            "element": element, "damage_type": "腐食", "grade_2019": "c", "p_table": p}  # fmt: skip


def _new(element: str, p: float) -> dict[str, Any]:
    return {"outcome": "new_element", "bridge": "b", "span": "1", "member_code": "Mg",
            "area": "東北", "element": element, "p_record": p}  # fmt: skip


FORECASTS = [_worse("0101", 0.2), _worse("0102", 0.4), _new("0101", 0.1), _new("0102", 0.3)]


def test_filled_rows_give_only_the_missing_keys_the_filled_outcome() -> None:
    for fill in (0, 1):
        rows = filled_rows(FORECASTS, {"b": _state(0.85)}, YEARS, 0.8, fill)
        assert [(r["outcome"], r["element"], r["y"]) for r in rows] == [
            ("worse", "0101", 1), ("worse", "0102", fill),
            ("new_element", "0101", 1), ("new_element", "0102", fill),
        ]  # fmt: skip
    # a bridge below the threshold stays unscored for worsening: renumbered keys are not filled
    rows = filled_rows(FORECASTS, {"b": _state(0.85)}, YEARS, 0.9, 1)
    assert [(r["outcome"], r["element"]) for r in rows] == [("new_element", "0101"),
                                                            ("new_element", "0102")]  # fmt: skip
    assert filled_rows(FORECASTS, {"b": None}, YEARS, 0.8, 1) == []


def test_left_out_describes_each_reason_with_the_reported_model() -> None:
    out = left_out(FORECASTS, {"b": _state(0.85)}, YEARS, 0.8)
    assert out["worse_scored"] == {"forecasts": 1, "bridges": 1, "model": "table",
                                   "mean_forecast": 0.2, "areas": {"東北": 1.0}}  # fmt: skip
    assert out["worse_not_found"]["mean_forecast"] == 0.4
    assert out["new_element_not_listed"]["model"] == "record"
    assert out["new_element_not_listed"]["mean_forecast"] == 0.3
    renumbered = left_out(FORECASTS, {"b": _state(0.5)}, YEARS, 0.8)
    assert renumbered["worse_bridge_renumbered"]["forecasts"] == 2
    assert left_out(FORECASTS, {"b": None}, YEARS)["worse_bridge_not_fetched"]["forecasts"] == 2
