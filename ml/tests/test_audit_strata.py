import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cgm_ml.eval.audit_strata import (
    CLASSES,
    auroc,
    ceiling_auroc,
    steps,
    stratified_auroc,
    type_quantities,
)


def test_steps() -> None:
    assert steps("b", "d") == 2
    assert steps("d", "b") == -2
    assert steps("c", "c") == 0
    assert steps("x", "c") == 0


def test_auroc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(1)
    pos = rng.integers(0, 5, 40).astype(float)
    con = rng.integers(0, 4, 60).astype(float)
    y = np.r_[np.ones(40), np.zeros(60)]
    assert auroc(pos, con) == pytest.approx(roc_auc_score(y, np.r_[pos, con]))


def test_stratified_auroc_weights_strata() -> None:
    # stratum s1: positives all above controls (AUROC 1); s2: all below (AUROC 0)
    delta = np.array([1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    positive = np.array([True, True, False, False, True, False, False, False])
    control = ~positive
    strata = np.array(["s1", "s1", "s1", "s1", "s2", "s2", "s2", "s2"])
    w1 = 2 * 2 / 5
    w2 = 1 * 3 / 5
    expected = (w1 * 1.0 + w2 * 0.0) / (w1 + w2)
    f = stratified_auroc(delta, positive, control, strata)
    assert f(np.arange(8)) == pytest.approx(expected)


def test_stratified_auroc_ignores_strata_without_controls() -> None:
    delta = np.array([1.0, 0.0, 5.0])
    positive = np.array([True, False, True])
    control = ~positive
    strata = np.array(["s1", "s1", "s2"])  # s2 has no control
    assert stratified_auroc(delta, positive, control, strata)(np.arange(3)) == pytest.approx(1.0)


def test_ceiling_extremes() -> None:
    positive = np.array([True, True, False, False])
    control = ~positive
    strata = np.array(["s"] * 4)
    noise = np.array([-0.1, 0.1, -0.05, 0.05])
    zero = np.zeros(4)
    assert ceiling_auroc(zero, positive, control, strata, noise) == pytest.approx(0.5, abs=0.01)
    big = np.array([5.0, 5.0, 0.0, 0.0])
    assert ceiling_auroc(big, positive, control, strata, noise) == pytest.approx(1.0)
    # no noise: a positive shift always wins
    assert ceiling_auroc(big, positive, control, strata, np.zeros(4)) == pytest.approx(1.0)


def test_classes_cover_corrosion_worsening() -> None:
    members = set().union(*CLASSES.values())
    assert members == {("b", "c"), ("d", "e"), ("b", "d"), ("c", "e"), ("b", "e")}


def test_type_quantities_on_a_synthetic_cohort() -> None:
    # visible change follows the grade change exactly in region R1 and not at all in R2
    rng = np.random.default_rng(0)
    rows = []
    for region, follows in (("R1", True), ("R2", False)):
        for k in range(60):
            g0 = "b"
            g1 = "d" if k < 20 else "b"
            change = "worse" if g1 != g0 else "same"
            d = (0.5 if follows and change == "worse" else 0.0) + rng.normal(0, 0.05)
            rows.append(
                (region, f"{region}-u{k % 10}", g0, g1, change, d, 0.75 if g1 == "d" else 0.25)
            )
    area = np.array([r[0] for r in rows])
    q = type_quantities(
        delta=np.array([r[5] for r in rows]),
        change=np.array([r[4] for r in rows]),
        g0=np.array([r[2] for r in rows]),
        g1=np.array([r[3] for r in rows]),
        area=area,
        units=[r[1] for r in rows],
        current_severity=np.array([r[6] for r in rows]),
        noise=np.array([0.05, -0.05, 0.02, -0.02]),
        n_boot=50,
        corrosion=True,
    )
    b = q["by_previous_grade"]
    assert 0.65 < b["estimate"] < 0.85  # R1 near 1, R2 near 0.5, equal weights
    assert b["ceiling"] == pytest.approx(1.0)  # m(d) - m(b) = 0.5 dwarfs the noise
    assert q["classes"]["depth"]["worse"] == 40
    assert q["classes"]["extent"]["worse"] == 0
    assert q["mean_visible_severity_by_grade"] == {"b": 0.25, "d": 0.75}
