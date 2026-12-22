"""Bridge-level triage (plan P1, S5) on a world whose answers are known."""

import json
from typing import Any

import numpy as np
import pytest

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from cgm_ml.eval.bridges import (
    RECORDS,
    Bridges,
    Train,
    evaluate,
    evaluate_group,
    record_reading,
    screen_threshold,
    stratified_auroc,
    summary,
    system_reading,
)

SPLITS = ("test_id", "test_temporal", "test_ood_office")


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": damage_type,
                       "degree": degree, "secondary": []}, ensure_ascii=False)  # fmt: skip


def _world(
    n_bridges: int = 60,
) -> tuple[list[dict[str, Any]], dict[str, str | None], dict[str, dict[str, str]]]:
    """Every third bridge is diagnosed III and has 6 severe photographs of its 10; the others have
    2 (I or II). The fine-tuned model reads every photograph as recorded; the zero-shot model calls
    every photograph corrosion c (never severe); the over-caller calls every photograph corrosion e."""
    rows, diagnosis = [], {}
    answers: dict[str, dict[str, str]] = {"FT": {}, "ZS": {}, "OVER": {}}
    for b in range(n_bridges):
        positive = b % 3 == 0
        for p in range(10):
            rid = f"b{b}p{p}"
            severe = p < (6 if positive else 2)
            degree = "e" if severe else "b"
            rows.append({"id": rid, "setting": "PM",
                         "gold": gold_to_json(GoldRecord(damage_type="腐食", degree=degree)),
                         "meta": {"bridge": f"B{b}", "cluster": f"u{b // 2}",
                                  "split": SPLITS[(b // 3) % 3]}})  # fmt: skip
            diagnosis[rid] = "Ⅲ" if positive else ("Ⅱ" if b % 2 else "Ⅰ")
            answers["FT"][rid] = _answer("腐食", degree)
            answers["ZS"][rid] = _answer("腐食", "c")
            answers["OVER"][rid] = _answer("腐食", "e")
    return rows, diagnosis, answers


def _train(n: int = 40) -> Train:
    golds, split = [], {}
    for b in range(n):
        positive = b % 4 == 0
        for p in range(10):
            rid = f"t{b}p{p}"
            severe = p < (5 + b % 3 if positive else b % 3)
            golds.append({"record_id": rid, "bridge_id": f"T{b}", "diagnosis": "Ⅲ" if positive else "Ⅱ",
                          "damage_type": "腐食", "degree": "d" if severe else "c"})  # fmt: skip
            split[rid] = "train"
    golds.append({"record_id": "x", "bridge_id": "X", "diagnosis": "Ⅲ", "damage_type": "腐食",
                  "degree": "e"})  # not a train photograph  # fmt: skip
    return Train.of(golds, split)


def test_stratified_auroc_counts_pairs_within_groups() -> None:
    score = np.array([5.0, 1.0, 50.0, 40.0])
    positive = np.array([True, False, True, False])
    group = np.array(["a", "a", "b", "b"])
    idx = np.arange(4)
    assert stratified_auroc(score, positive, group)(idx) == 1.0
    assert stratified_auroc(score, positive, np.array(["x"] * 4))(idx) == 0.75  # 5 < 40 pooled
    ties = stratified_auroc(np.array([1.0, 1.0]), np.array([True, False]), np.array(["a", "a"]))
    assert ties(np.arange(2)) == 0.5
    alone = stratified_auroc(score, np.array([True, True, False, False]), group)
    assert np.isnan(alone(np.array([0, 1])))  # no negative in the replicate


def test_screen_threshold() -> None:
    counts = np.array([10.0, 8.0, 3.0, 1.0, 0.0])
    positive = np.array([True, True, True, False, False])
    assert screen_threshold(counts, positive, 0.9) == 3  # >= 3 keeps all three positives
    assert screen_threshold(counts, positive, 0.6) == 8


def test_bridges_check_one_unit_per_bridge() -> None:
    rows, diagnosis, _ = _world(6)
    rows[1]["meta"] = {**rows[1]["meta"], "cluster": "elsewhere"}
    with pytest.raises(ValueError, match="more than one"):
        Bridges.of(rows, diagnosis)


def test_evaluate_on_known_world() -> None:
    rows, diagnosis, answers = _world()
    b = Bridges.of(rows, diagnosis)
    assert (
        len(b.ids) == 60 and b.positive.sum() == 20 and set(b.group) == {"ID", "temporal", "OOD"}
    )
    readings = {RECORDS: record_reading(rows)}
    for name in ("FT", "ZS", "OVER"):
        readings[name] = system_reading(rows, answers[name])
    report = evaluate(b, readings, _train(), fine_tuned="FT", zero_shot="ZS", n_boot=300,
                      n_boot_described=50)  # fmt: skip
    t = report["tests"]
    assert t["H1"]["estimate"] == 0.0 and t["H1"]["p_above"] == 0.0 and t["H1"]["supported"]
    assert t["H1"]["records"] == 1.0
    assert t["H2"]["zero_shot"] == 0.5 and t["H2"]["estimate"] == 0.5 and t["H2"]["supported"]
    r = report["readers"]
    assert r["ZS"]["severe_photographs"] == 0
    assert r["OVER"]["severe_ratio_to_records"] == 3.0  # 600 against 20 x 6 + 40 x 2
    assert r["OVER"]["auroc"]["estimate"] == 0.5  # every bridge has 10 severe photographs
    assert r[RECORDS]["auroc_learned"]["estimate"] == 1.0
    assert report["train"]["screen_k"] >= 5
    assert r[RECORDS]["screen"]["sensitivity"]["estimate"] == 1.0
    assert r["ZS"]["screen"]["sensitivity"]["estimate"] == 0.0
    assert report["families_on_positive"][RECORDS] == {"corrosion": 120}
    assert report["differences"]["ZS - FT"]["estimate"] == -0.5
    assert report["photographs"]["estimate"] == 0.5  # every bridge has 10 photographs
    assert report["differences"]["records - photographs"]["estimate"] == 0.5
    other = evaluate_group(b, readings, "ID", 50)
    assert other["FT"]["minus_records"]["estimate"] == 0.0
    text = summary(report)
    assert "| H1 fine-tuned - records (AUROC) | +0.000" in text and "| ZS | 0.500" in text
