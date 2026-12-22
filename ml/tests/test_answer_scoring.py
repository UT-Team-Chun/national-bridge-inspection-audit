"""The audit's score against stricter readings of the same answers."""

import json

import numpy as np
import pytest

from cgm_ml.eval.answer_scoring import classify_answer, group_quantities, photo_scores
from cgm_ml.eval.audit import Rater, answer_severity


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "所見", "damage_type": damage_type, "degree": degree,
                       "secondary": []}, ensure_ascii=False)  # fmt: skip


def test_classes_against_the_recorded_type() -> None:
    assert classify_answer(_answer("腐食", "d"), "腐食")[0] == "same_type"
    assert classify_answer(_answer("防食機能の劣化", "e"), "腐食")[:2] == ("same_family", 1.0)
    assert classify_answer(_answer("ひびわれ", "c"), "腐食")[0] == "other_family"
    assert classify_answer(_answer("腐食", "a"), "腐食")[:2] == ("no_damage", 0.0)
    assert classify_answer("not json", "腐食")[0] == "unparsed"


def test_registered_score_matches_the_audit() -> None:
    answers = [
        _answer("腐食", "d"),
        _answer("防食機能の劣化", "e"),
        _answer("ひびわれ", "c"),
        "bad",
    ]
    scores, _ = photo_scores(answers, "腐食")
    expected = np.mean([v for v in (answer_severity(a, "腐食") for a in answers) if v is not None])
    assert scores["registered"] == pytest.approx(expected)
    # coating e is left out of the stricter scores
    assert scores["same_type_only"] == pytest.approx(answer_severity(_answer("腐食", "d"), "腐食"))
    assert scores["detected_share"] == pytest.approx(1 / 3)
    assert scores["grade_if_detected"] == scores["same_type_only"]


def test_group_quantities_compare_worse_with_unchanged() -> None:
    rows, greedy = [], {}
    for i in range(12):
        change = "worse" if i < 6 else "same"
        rows.append({"damage_type": "腐食", "change": change, "g0": "b", "g1": "d" if change == "worse" else "b",
                     "unit": f"u{i % 3}", "area": "x", "previous": [{"image_hash": f"h{i}"}],
                     "current": [{"record_id": f"r{i}"}]})  # fmt: skip
        greedy[f"prev:h{i}"] = _answer("腐食", "b")
        # worsened damages read as corrosion d; unchanged ones as coating e (same family, top grade)
        greedy[f"cur:r{i}"] = (
            _answer("腐食", "d") if change == "worse" else _answer("防食機能の劣化", "e")
        )
    q = group_quantities(rows, Rater(greedy=greedy, samples={}), "腐食", n_boot=20)
    assert q["same_family_types"] == {"防食機能の劣化": 6}
    # the registered score sees the unchanged damages as heavier; the stricter score drops them
    assert q["scores"]["registered"]["worse"]["estimate"] == 0.0
    assert q["scores"]["same_type_only"]["pairs"] == 6
    assert q["composition"]["current|b"]["same_family"] == 6


def test_family_dropped_leaves_out_only_the_family() -> None:
    answers = [_answer("腐食", "b"), _answer("防食機能の劣化", "e"), _answer("ひびわれ", "c")]
    scores, _ = photo_scores(answers, "腐食")
    b = answer_severity(_answer("腐食", "b"), "腐食")
    assert scores["family_dropped"] == pytest.approx((b + 0.0) / 2)
    assert scores["registered"] == pytest.approx((b + 1.0 + 0.0) / 3)


def test_regional_contrast_for_corrosion() -> None:
    rows, greedy = [], {}
    for i in range(24):
        area = "北海道" if i < 12 else "近畿"
        change = "worse" if i % 2 == 0 else "same"
        rows.append({"damage_type": "腐食", "change": change, "g0": "b", "g1": "d" if change == "worse" else "b",
                     "unit": f"u{i % 6}", "area": area, "previous": [{"image_hash": f"h{i}"}],
                     "current": [{"record_id": f"r{i}"}]})  # fmt: skip
        greedy[f"prev:h{i}"] = _answer("腐食", "b")
        visible = change == "worse" and area == "近畿"
        greedy[f"cur:r{i}"] = _answer("腐食", "d" if visible else "b")
    q = group_quantities(rows, Rater(greedy=greedy, samples={}), "腐食", n_boot=20)
    regions = q["scores"]["same_type_only"]["regions"]
    assert regions["other"]["estimate"] == 1.0 and regions["focus"]["estimate"] == 0.5
    assert regions["difference"]["estimate"] == pytest.approx(0.5)
