"""The confirmation's within-region AUROCs: corrosion followed outside the focus, not inside."""

import json

import numpy as np

from cgm_ml.eval.audit import Rater
from cgm_ml.eval.region_contrast import (
    contrast,
    decide,
    finite_p,
    visible_changes,
    within_region_auroc,
)

GRADES = ("a", "b", "c", "d", "e")


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "所見", "damage_type": damage_type, "degree": degree,
                       "secondary": []}, ensure_ascii=False)  # fmt: skip


def _world(shift_shikoku: float = 0.0) -> tuple[list[dict], Rater]:
    """Corrosion recorded worse looks worse only outside Hokkaido and Shikoku; cracking looks worse
    everywhere; ``shift_shikoku`` raises every current photograph of Shikoku (a camera change)."""
    rng = np.random.default_rng(0)
    greedy: dict[str, str] = {}
    samples: dict[str, list[str]] = {}

    def photo(pid: str, damage_type: str, level: float) -> None:
        answers = [GRADES[int(np.clip(round(level + rng.normal(0, 0.4)), 0, 4))] for _ in range(9)]
        greedy[pid] = _answer(damage_type, answers[0])
        samples[pid] = [_answer(damage_type, g) for g in answers[1:]]

    cross = []
    for i in range(1800):
        region, j = ("北海道", "四国", "近畿")[i % 3], i // 3
        damage_type = ("腐食", "ひびわれ")[j % 2]
        worse = (j // 2) % (3 if region == "四国" else 5) == 0  # more recorded worse in Shikoku
        visible = worse and (damage_type == "ひびわれ" or region == "近畿")
        shift = shift_shikoku if region == "四国" else 0.0
        photo(f"prev:p{i}", damage_type, 1.5)
        photo(f"cur:c{i}", damage_type, 1.5 + shift + (1.0 if visible else 0.0))
        cross.append({"damage": f"d{i}", "unit": f"{region}-u{i % 45}", "area": region,
                      "office": f"{region}-o{i % 5}", "damage_type": damage_type, "g0": "c",
                      "g1": "d" if worse else "c", "change": "worse" if worse else "same",
                      "previous": [{"image_hash": f"p{i}"}], "current": [{"record_id": f"c{i}"}]})  # fmt: skip
    return cross, Rater(greedy, samples)


def test_corrosion_followed_outside_the_focus_only() -> None:
    cross, rater = _world()
    r = contrast(cross, rater, n_boot=150)
    assert r["corrosion_other"]["estimate"] > 0.8 and r["corrosion_other"]["p_above"] == 0.0
    assert 0.4 < r["corrosion_focus"]["estimate"] < 0.6
    assert (
        r["corrosion_difference"]["estimate"] > 0.2 and r["corrosion_difference"]["p_above"] == 0.0
    )
    assert r["cracking"]["estimate"] > 0.8
    assert set(r["by_region"]) == {"北海道", "四国", "近畿"}
    assert (
        r["office_clusters"]["corrosion_difference"]["estimate"]
        == r["corrosion_difference"]["estimate"]
    )
    assert "without_largest_site" in r and set(r["corrosion_transitions"]) == {"other", "focus"}


def test_a_regions_constant_shift_cancels_within_regions() -> None:
    """Shikoku's current photographs all look one grade heavier, recorded worse or not: pooled over
    the focus regions that shift would separate Shikoku from Hokkaido, within them it cancels."""
    plain, rater_plain = _world()
    shifted, rater_shifted = _world(shift_shikoku=1.0)
    a = contrast(plain, rater_plain, n_boot=50)["corrosion_focus"]["estimate"]
    b = contrast(shifted, rater_shifted, n_boot=50)["corrosion_focus"]["estimate"]
    assert abs(a - b) < 0.05
    # the same quantity pooled across the two regions moves with the shift
    _, change, delta = visible_changes(shifted, rater_shifted)
    area = np.array([r["area"] for r in shifted])
    damage_type = np.array([r["damage_type"] for r in shifted])
    mask = (damage_type == "腐食") & np.isin(area, ("北海道", "四国"))
    within = within_region_auroc(change, delta, mask, area)(np.arange(len(shifted)))
    pooled = within_region_auroc(change, delta, mask, np.array(["all"] * len(shifted)))(
        np.arange(len(shifted))
    )
    assert abs(within - 0.5) < 0.1 and pooled - within > 0.1


def test_decisions_only_for_the_primary_rater_and_after_the_prerequisite() -> None:
    cross, rater = _world()
    r = contrast(cross, rater, n_boot=100)
    audit_rater = {"decisions": {"H1": {"estimate": 0.7, "p_above": 0.0, "supported": True}}}
    d = decide(audit_rater, r, primary=True)
    assert d["interpreted"] and all(d[k]["supported"] for k in ("V-H2", "V-H3", "V-H4"))
    assert all(v is None for k in ("V-H1", "V-H2", "V-H3", "V-H4")
               for v in [decide(audit_rater, r, primary=False)[k]["supported"]])  # fmt: skip
    audit_rater["decisions"]["H1"]["supported"] = False
    d = decide(audit_rater, r, primary=True)
    assert not d["interpreted"] and d["V-H3"]["supported"] is None and d["V-H3"]["p_holm"] >= 0


def test_regions_weighted_as_van_elteren() -> None:
    """Region A: 10 worse, 1,000 same, no signal (AUROC 0.5); region B: 10 worse, 20 same, perfect
    (1.0). Van Elteren weights 10*1000/1011 and 10*20/31 give about 0.697 (n_worse x n_same would
    give about 0.510, region A all but alone)."""
    change = np.array(["worse"] * 10 + ["same"] * 1000 + ["worse"] * 10 + ["same"] * 20)
    delta = np.array([0.0] * 1010 + [1.0] * 10 + [0.0] * 20)
    region = np.array(["A"] * 1010 + ["B"] * 30)
    auroc = within_region_auroc(change, delta, np.ones(len(change), dtype=bool), region)
    w_a, w_b = 10 * 1000 / 1011, 10 * 20 / 31
    assert abs(auroc(np.arange(len(change))) - (0.5 * w_a + 1.0 * w_b) / (w_a + w_b)) < 1e-9


def test_a_p_value_without_finite_replicates_is_never_supported() -> None:
    assert finite_p({"p_above": float("nan")}) == 1.0 and finite_p({}) == 1.0
    assert finite_p({"p_above": 0.01}) == 0.01


def test_sensitivities_are_described() -> None:
    cross, rater = _world()
    r = contrast(cross, rater, n_boot=50)
    assert "worse_b_to_d_only" in r and r["office_clusters"]["damages_without_office"] == 0
