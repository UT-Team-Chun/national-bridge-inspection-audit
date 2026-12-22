"""The experts' check of visible change: estimates on a world whose answers are known."""

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from openpyxl import load_workbook
from PIL import Image

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.eval.audit_strata import auroc
from cgm_ml.expert.analysis import cohen_kappa, krippendorff_alpha
from cgm_ml.expert.change_analysis import (
    BETTER,
    DIFFER,
    MIN_AUROC,
    SAME,
    VALIDITY,
    WORSE,
    CrossArrays,
    analyse,
    boundary,
    direction,
    interval,
    item_sides,
    load_items,
    read_answers,
    render,
    substantive,
    validity,
    weighted_auroc,
)
from cgm_ml.expert.change_workbook import (
    BOUNDARY,
    LEGACY_BOUNDARY,
    ChangeAnswer,
    ChangeItem,
    build_change_workbook,
)

# cell -> (size, [(direction both raters give, number of items)]); E7's visible change is the suffix
WORLD = {
    "same|flat": (1000, [(SAME, 18), (WORSE, 2)]),
    "same|up": (50, [(WORSE, 5), (SAME, 5)]),
    "worse|flat": (100, [(WORSE, 5), (SAME, 5)]),
    "worse|up": (10, [(WORSE, 10)]),
    "better|down": (60, [(BETTER, 10)]),
    "better|flat": (40, [(BETTER, 6), (SAME, 4)]),
}


def _q1(answer: str, first_is_previous: bool) -> str:
    """The Q1 choice that gives ``answer`` for this photograph order."""
    if answer == SAME:
        return "同程度"
    previous_first = "写真 1" if first_is_previous else "写真 2"
    current_first = "写真 2" if first_is_previous else "写真 1"
    return current_first if answer == WORSE else previous_first


def _world() -> tuple[list[dict[str, Any]], dict[str, list[tuple[str, ChangeAnswer]]], dict[str, int],
                      dict[str, dict[str, Any]]]:  # fmt: skip
    key, answers, records = [], {}, {}
    n = 0
    for cell, (_, plan) in WORLD.items():
        for answer, count in plan:
            for _ in range(count):
                n += 1
                item_id, first_is_previous = f"C{n:04d}", n % 2 == 0
                key.append({"item_id": item_id, "kind": "cross", "damage": f"d{n}", "cell": cell,
                            "first_is_previous": first_is_previous})  # fmt: skip
                q1 = _q1(answer, first_is_previous)
                grades = ("c", "d") if first_is_previous else ("d", "c")  # previous c, current d
                answers[item_id] = [
                    (r, ChangeAnswer(item_id, q1, *grades, None, True)) for r in ("R1", "R2")
                ]
                records[f"d{n}"] = {"damage": f"d{n}", "unit": f"s{n % 7}", "g0": "c", "g1": "d"}
    for i in range(8):
        n += 1
        item_id = f"C{n:04d}"
        key.append({"item_id": item_id, "kind": "control", "damage": f"w{i}", "cell": "control"})
        q1 = "写真 1" if i == 0 else "同程度"
        answers[item_id] = [
            (r, ChangeAnswer(item_id, q1, "c", "c", None, True)) for r in ("R1", "R3")
        ]
        records[f"w{i}"] = {"damage": f"w{i}", "unit": f"s{i % 7}"}
    return key, answers, {cell: size for cell, (size, _) in WORLD.items()}, records


def test_directions_follow_the_photograph_order() -> None:
    assert direction("写真 2", True) == WORSE and direction("写真 2", False) == BETTER
    assert direction("写真 1", True) == BETTER and direction("写真 1", False) == WORSE
    assert direction("同程度", True) == SAME and direction("写真 1", None) == DIFFER
    assert direction("判断できない", True) is None
    assert direction("判断できない", True, unsure_as_same=True) == SAME
    assert direction(None, True) is None


def test_weighted_estimates_and_tests() -> None:
    key, answers, sizes, records = _world()
    report = analyse(key, answers, sizes, records, n_boot=300)
    e = report["estimates"]
    assert math.isclose(e["E1"]["estimate"], (1000 * 2 / 20 + 50 * 0.5) / 1050)
    assert math.isclose(e["E1_net"]["estimate"], e["E1"]["estimate"])  # nobody saw an improvement
    assert math.isclose(e["E2"]["estimate"], 1 - (100 * 0.5 + 10 * 1.0) / 110)
    assert math.isclose(e["E3"]["estimate"], (60 * 1.0 + 40 * 0.6) / 100)
    assert math.isclose(e["control_false_change"]["estimate"], 1 / 8)
    assert e["kappa_rater"]["estimate"] > 0.3 and report["kappa_n"] == 70
    t = report["tests"]
    assert t["prerequisite"]["met"] and t["E-H1"]["supported"] and t["E-H2"]["supported"]
    assert (
        report["grades"]["current"]["exact"] == 1.0
        and report["grades"]["previous"]["exact"] == 1.0
    )
    assert report["agreement"]["direction_alpha"] == 1.0  # both raters always agree here
    assert report["cells"]["same|flat"] == {"size": 1000, "items": 20, "decisive": 20}
    assert set(report["site_bootstrap"]) == set(report["estimates"])


def test_unsure_answers_are_left_out_or_counted_as_same() -> None:
    key, answers, sizes, records = _world()
    first = next(k for k in key if k["cell"] == "worse|up")
    answers[first["item_id"]] = [(r, ChangeAnswer(first["item_id"], "判断できない", None, None, None, False))
                                 for r in ("R1", "R2")]  # fmt: skip
    report = analyse(key, answers, sizes, records, n_boot=50)
    assert report["cells"]["worse|up"]["decisive"] == 9 and report["unsure"] == 2
    # counted as the same, that damage is no longer seen worse
    assert report["unsure_as_same"]["E2"]["estimate"] > report["estimates"]["E2"]["estimate"]


def test_returned_workbooks_are_read_by_rater(tmp_path: Path) -> None:
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(photo)
    items = [
        ChangeItem("C0001", photo, photo, "腐食・主桁（鋼）"),
        ChangeItem("C0002", photo, photo, "腐食"),
    ]
    returned = tmp_path / "returned"
    returned.mkdir()
    path = build_change_workbook(items, returned / "R2_01.xlsx", title="t")
    wb = load_workbook(path)
    ws = wb["評価"]
    ws["E2"], ws["F2"], ws["G2"] = "写真 2", "c", "d"
    wb.save(path)
    answers, files = read_answers(returned)
    assert files == ["R2_01.xlsx"]
    assert answers["C0001"][0][0] == "R2" and answers["C0001"][0][1].more_severe == "写真 2"
    assert answers["C0002"][0][1].more_severe is None
    with pytest.raises(KeyError):
        _ = answers["C0003"]


def test_checks_are_described_and_never_change_the_estimates() -> None:
    key, answers, sizes, records = _world()
    plain = analyse(key, answers, sizes, records, n_boot=50)
    cross = [k for k in key if k["kind"] == "cross"]
    # an attention row per rater: R1 passes, R2 does not
    key.append({"item_id": "A0001", "kind": "attention", "damage": cross[0]["damage"],
                "cell": "attention", "of": cross[0]["item_id"]})  # fmt: skip
    answers["A0001"] = [
        ("R1", ChangeAnswer("A0001", "同程度", "c", "c", None, True, "同じ場所", "写真 1")),
        ("R2", ChangeAnswer("A0001", "写真 1", "c", "d", None, True, "違う場所", "写真 2")),
    ]
    # a repeat of the first cross item with the sides swapped; R1 answers it the same way in time
    first = cross[0]
    key.append({"item_id": "R0001", "kind": "repeat", "damage": first["damage"], "cell": first["cell"],
                "of": first["item_id"], "first_is_previous": not first["first_is_previous"]})  # fmt: skip
    q1 = answers[first["item_id"]][0][1].more_severe
    swapped = {"写真 1": "写真 2", "写真 2": "写真 1"}.get(q1, q1)
    answers["R0001"] = [("R1", ChangeAnswer("R0001", swapped, "c", "d", None, True))]
    report = analyse(key, answers, sizes, records, n_boot=50)
    assert report["estimates"]["E1"] == plain["estimates"]["E1"]  # the checks stay out
    c = report["checks"]
    assert c["attention"]["raters"] == {
        "R1": {"rows": 1, "passed": 1},
        "R2": {"rows": 1, "passed": 0},
    }
    assert c["attention"]["flagged"] == ["R2"] and c["without_flagged_raters"] is not None
    assert c["repeat"] == {"pairs": 1, "same_direction": 1.0, "kappa": c["repeat"]["kappa"]}
    assert c["same_place"]["items_seen_as_two_places"] == 0 and c["without_two_places"] is None
    assert math.isnan(c["earlier"]["named_the_earlier"])  # nobody answered Q5 on the cross items


# --- 2026-12-07: substantive agreement, types, cohorts and one photograph -------------------------

# cell -> (N_h, [(majority both raters give, E7's delta_v, items)]): 20 items per cell, so the
# weights N_h / m_h are whole numbers and the population is each item repeated that many times
BIASED = {
    "same|flat": (2000, [(SAME, 0.0, 8), (SAME, 0.1, 8), (WORSE, 0.2, 2), (BETTER, -0.2, 2)]),
    "same|up": (60, [(WORSE, 0.8, 12), (SAME, 0.6, 8)]),
    "same|down": (60, [(BETTER, -0.8, 12), (SAME, -0.6, 8)]),
    "worse|up": (40, [(WORSE, 0.9, 16), (SAME, 0.6, 4)]),
    "worse|flat": (400, [(WORSE, 0.1, 8), (SAME, 0.1, 12)]),  # ties with the same at 0.1
    "better|down": (40, [(BETTER, -0.9, 16), (SAME, -0.6, 4)]),
    "better|flat": (200, [(BETTER, -0.1, 6), (SAME, 0.0, 14)]),
}
VISIBLE_OF = {"up": WORSE, "flat": SAME, "down": BETTER}


def _cross_world(world: dict, *, cohort: str = "kanto", start: int = 0, tag: str = "d",
                 cluster: Any = None) -> tuple[list[dict[str, Any]], dict[str, list], int]:  # fmt: skip
    """Cross items with the 2026-12-07 key fields; ``cluster(n, cell)`` names the site unit."""
    key, answers, n = [], {}, start
    for cell, (size, plan) in world.items():
        for answer, delta, count in plan:
            for _ in range(count):
                n += 1
                item_id, fip = f"C{n:04d}", n % 2 == 0
                key.append({"item_id": item_id, "kind": "cross", "damage": f"{tag}{n}", "cell": cell,
                            "first_is_previous": fip, "cohort": cohort, "stratum": cell,
                            "stratum_size": size, "delta_v": delta,
                            "damage_type": "腐食" if n % 2 else "ひびわれ",
                            "cluster": cluster(n, cell) if cluster else f"{tag}s{n % 5}"})  # fmt: skip
                q1 = _q1(answer, fip)
                answers[item_id] = [
                    (
                        r,
                        ChangeAnswer(
                            item_id, q1, "c", "c", None, True, "同じ場所" if n % 3 else "違う場所"
                        ),
                    )
                    for r in ("R1", "R2")
                ]
    return key, answers, n


def _population(world: dict) -> tuple[list[str], list[str], list[float]]:
    """(E7's direction, the experts' majority, delta_v) of every damage the sample stands for."""
    visible, majority, delta = [], [], []
    for cell, (size, plan) in world.items():
        m = sum(count for _, _, count in plan)
        for answer, d, count in plan:
            reps = count * size // m
            visible += [VISIBLE_OF[cell.split("|")[1]]] * reps
            majority += [answer] * reps
            delta += [d] * reps
    return visible, majority, delta


def test_kappa_ipw_and_the_weighted_aurocs_recover_the_population() -> None:
    key, answers, _ = _cross_world(BIASED)
    sizes = {cell: size for cell, (size, _) in BIASED.items()}
    report = analyse(key, answers, sizes, {}, n_boot=200)
    v = report["validity"]
    visible, majority, delta = _population(BIASED)
    assert math.isclose(v["kappa_ipw"]["estimate"], cohen_kappa(visible, majority))
    sample_v = [VISIBLE_OF[k["cell"].split("|")[1]] for k in key]
    sample_m = [next(d for d in (WORSE, SAME, BETTER) if _q1(d, k["first_is_previous"]) ==
                     answers[k["item_id"]][0][1].more_severe) for k in key]  # fmt: skip
    assert math.isclose(v["kappa"]["estimate"], cohen_kappa(sample_v, sample_m))
    assert math.isclose(v["kappa"]["estimate"], report["estimates"]["kappa_rater"]["estimate"])
    assert abs(v["kappa"]["estimate"] - v["kappa_ipw"]["estimate"]) > 0.1  # the draw's bias
    d = np.array(delta)
    is_worse, is_same, is_better = (
        np.array([m == x for m in majority]) for x in (WORSE, SAME, BETTER)
    )
    assert math.isclose(v["auroc_worse"]["estimate"], auroc(d[is_worse], d[is_same]))
    assert math.isclose(v["auroc_better"]["estimate"], auroc(-d[is_better], -d[is_same]))
    sample_d = np.array([k["delta_v"] for k in key])
    s_worse, s_same = (np.array([m == x for m in sample_m]) for x in (WORSE, SAME))
    assert math.isclose(v["auroc_worse_unweighted"]["estimate"],
                        auroc(sample_d[s_worse], sample_d[s_same]))  # fmt: skip
    assert v["auroc_worse_unweighted"]["estimate"] > v["auroc_worse"]["estimate"] + 0.02
    for k in ("kappa_ipw", "auroc_worse", "auroc_better"):
        assert v[k]["low"] <= v[k]["estimate"] <= v[k]["high"]
    assert v["auroc_worse_n"] == {"positive": 38, "same": 66, "reported": True}
    assert report["tests"]["prerequisite"]["met"]
    assert v["substantive_agreement"] == (
        v["auroc_worse"]["low"] > 0.60 or v["kappa_ipw"]["low"] > 0.20
    )
    assert v["substantive_agreement"] and v["reading"] == "substantive"
    assert set(v["unclear_as_same"]) >= {"kappa_ipw", "auroc_worse", "substantive_agreement"}
    assert "| all | 140 |" in render(report) and "substantive" in render(report)


def test_the_bootstrap_resamples_site_units_within_cells() -> None:
    # every cell one site unit: each replicate draws back the same items, so no spread at all
    key, answers, _ = _cross_world(BIASED, cluster=lambda n, cell: f"site-{cell}")
    sizes = {cell: size for cell, (size, _) in BIASED.items()}
    v = analyse(key, answers, sizes, {}, n_boot=50)["validity"]
    for k in ("kappa", "kappa_ipw", "auroc_worse", "auroc_better", "E1"):
        assert math.isclose(v[k]["low"], v[k]["estimate"]) and math.isclose(
            v[k]["high"], v[k]["estimate"]
        )
    # one site per item: the intervals open up
    key, answers, _ = _cross_world(BIASED, cluster=lambda n, cell: f"site-{n}")
    v = analyse(key, answers, sizes, {}, n_boot=200)["validity"]
    assert v["kappa_ipw"]["high"] - v["kappa_ipw"]["low"] > 0.01


def test_aurocs_need_ten_items_a_side_and_unclear_counts_as_same_in_the_sensitivity() -> None:
    world = {
        "same|flat": (500, [(SAME, 0.0, 12), (WORSE, 0.1, 3)]),
        "worse|up": (30, [(WORSE, 0.8, 12)]),
        "better|down": (30, [(BETTER, -0.8, 4), (SAME, -0.5, 2)]),  # 4 better: under 10
    }
    key, answers, _ = _cross_world(world)
    sizes = {cell: size for cell, (size, _) in world.items()}
    unsure = [k for k in key if k["cell"] == "worse|up"][:3]
    for k in unsure:
        answers[k["item_id"]] = [(r, ChangeAnswer(k["item_id"], "判断できない", None, None, None, False))
                                 for r in ("R1", "R2")]  # fmt: skip
    v = analyse(key, answers, sizes, {}, n_boot=100)["validity"]
    assert v["auroc_better_n"] == {"positive": 4, "same": 14, "reported": False}
    assert math.isnan(v["auroc_better"]["estimate"]) and math.isnan(v["auroc_better"]["low"])
    assert v["auroc_worse_n"]["reported"] and math.isfinite(v["auroc_worse"]["estimate"])
    u = v["unclear_as_same"]
    assert v["decided"] == len(key) - 3 and u["decided"] == len(key)
    assert u["majority"][SAME] == v["majority"][SAME] + 3
    assert u["kappa_ipw"]["estimate"] < v["kappa_ipw"]["estimate"]


def test_by_type_splits_corrosion_and_cracking_with_the_same_weights() -> None:
    key, answers, sizes, records = _world()
    for k in key:  # odd damages corrosion, even cracking; Q4 on half of them
        k["damage_type"] = "腐食" if int(k["damage"].lstrip("dw")) % 2 else "ひびわれ"
    report = analyse(key, answers, sizes, records, n_boot=100)
    by_type = report["by_type"]
    assert set(by_type) == {"all", "corrosion", "cracking"}
    cross = [k for k in key if k["kind"] == "cross"]
    assert by_type["corrosion"]["items"] + by_type["cracking"]["items"] == len(cross)
    assert by_type["corrosion"]["cells"] == dict(sorted(Counter(
        k["cell"] for k in cross if k["damage_type"] == "腐食").items()))  # fmt: skip
    assert math.isclose(by_type["all"]["E1"]["estimate"], report["estimates"]["E1"]["estimate"])
    assert math.isclose(by_type["all"]["E2"]["estimate"], report["estimates"]["E2"]["estimate"])
    # E1 of corrosion: each item weighted N_h / m_h, m_h counted over every type of its cell
    num = den = 0.0
    for cell in ("same|flat", "same|up"):
        members = [k for k in cross if k["cell"] == cell]
        for k in members:
            if k["damage_type"] != "腐食":
                continue
            w = sizes[cell] / len(members)
            seen = {"写真 1": not k["first_is_previous"], "写真 2": k["first_is_previous"]}
            worse = seen.get(answers[k["item_id"]][0][1].more_severe, False)
            num, den = num + w * worse, den + w
    assert math.isclose(by_type["corrosion"]["E1"]["estimate"], num / den)
    assert by_type["corrosion"]["agreement"]["direction_alpha"] == 1.0
    for name in ("corrosion", "cracking"):
        assert by_type[name]["reading"] in ("substantive", "not_shown")
        assert by_type[name]["auroc_worse_n"]["reported"] is False  # no delta_v in this key
    assert report["validity"]["reading"] in ("substantive", "beyond_chance_only", "not_shown")


def test_chubu_is_read_apart_and_never_pooled_with_kanto() -> None:
    key, answers, sizes, records = _world()
    plain = analyse(key, answers, sizes, records, n_boot=100)
    chubu_world = {"same|flat": (3000, [(WORSE, 0.2, 10)]), "worse|up": (20, [(WORSE, 0.9, 10)]),
                   "better|down": (40, [(BETTER, -0.9, 6), (SAME, -0.5, 4)])}  # fmt: skip
    c_key, c_answers, n = _cross_world(chubu_world, cohort="chubu", start=1000, tag="t")
    for i in range(4):
        item_id = f"C{n + 1 + i:04d}"
        c_key.append({"item_id": item_id, "kind": "control", "damage": f"tw{i}", "cell": "control",
                      "cohort": "chubu", "stratum": "control", "stratum_size": None})  # fmt: skip
        c_answers[item_id] = [(r, ChangeAnswer(item_id, "写真 2" if i < 2 else "同程度", "c", "c",
                                               None, True)) for r in ("R1", "R2")]  # fmt: skip
    report = analyse([*key, *c_key], {**answers, **c_answers}, sizes, records, n_boot=100)
    for k in ("estimates", "tests", "cells", "theta", "unsure_as_same", "kappa_n"):
        assert report[k] == plain[k]  # Kanto's confirmatory reading does not move
    assert report["cohorts"] == {"kanto": {"cross": 70, "control": 8},
                                 "chubu": {"cross": 30, "control": 4}}  # fmt: skip
    chubu = report["by_cohort"]["chubu"]
    assert chubu["role"].startswith("described")
    assert report["by_cohort"]["kanto"]["role"] == "confirmatory"
    assert chubu["cells"]["same|flat"] == {
        "size": 3000,
        "items": 10,
        "decisive": 10,
    }  # the key's N_h
    assert math.isclose(
        chubu["estimates"]["E1"]["estimate"], 1.0
    )  # every unchanged one seen worse
    assert math.isclose(chubu["estimates"]["control_false_change"]["estimate"], 0.5)
    assert "kappa_ipw" in chubu["by_type"]["all"] and "single_photo" in chubu
    with pytest.raises(ValueError, match="in the key"):
        analyse([*key, *c_key], {**answers, **c_answers}, sizes, records, n_boot=10,
                chubu_sizes={"same|flat": 2999, "worse|up": 20, "better|down": 40})  # fmt: skip
    assert "Chubu (described" in render(report)


SEV = {"b": 0.2, "c": 0.4, "d": 0.6, "e": 0.8}
SECTION, COAT = LEGACY_BOUNDARY  # the answers of 2026-12-07, still read
NEW_DEEP, NEW_SURFACE, NEW_COAT, NEITHER, UNCLEAR = BOUNDARY  # the five of 2026-12-08
E7_COAT = {"防食機能の劣化": 6, "腐食": 3}
E7_CORR = {"腐食": 8, "損傷なし": 1}
E7_NONE = {"損傷なし": 9}
E7_SPLIT = {"腐食": 5, "防食機能の劣化": 4}


def _p(grade: str, recorded: str, said: tuple, e7: dict, grade2: str | None = None) -> tuple:
    """One photograph: the two raters' grades, its recorded grade, E7's severity, Q6/Q7, E7."""
    return (grade, grade2 or grade), recorded, SEV[grade], said, e7


# (cell, damage type, previous photograph, current photograph)
PHOTO_WORLD = [
    ("same|flat", "腐食", _p("b", "c", (COAT, COAT), E7_COAT), _p("b", "c", (COAT, COAT), E7_COAT)),
    ("same|flat", "腐食", _p("c", "c", (COAT, COAT), E7_COAT), _p("c", "c", (COAT, COAT), E7_SPLIT)),
    ("same|flat", "腐食", _p("d", "c", (COAT, COAT), E7_COAT), _p("d", "c", (SECTION, SECTION), E7_CORR)),
    ("same|flat", "腐食", _p("e", "c", (SECTION, SECTION), E7_CORR), _p("e", "c", (SECTION, SECTION), E7_CORR)),
    ("same|flat", "腐食", _p("b", "c", (SECTION, SECTION), E7_CORR), _p("c", "c", (SECTION, SECTION), E7_CORR)),
    ("same|flat", "腐食", _p("d", "c", (NEITHER, NEITHER), E7_NONE), _p("e", "c", (NEITHER, NEITHER), E7_NONE)),
    ("same|flat", "腐食", _p("b", "c", (SECTION, COAT), E7_SPLIT), _p("c", "c", (UNCLEAR, UNCLEAR), E7_CORR)),
    ("same|flat", "腐食", _p("d", "c", (SECTION, SECTION), E7_CORR, "e"), _p("e", "c", (SECTION, None), E7_CORR)),
    ("worse|up", "腐食", _p("b", "b", (SECTION, SECTION), E7_CORR), _p("d", "d", (SECTION, SECTION), E7_CORR)),
    ("worse|up", "腐食", _p("b", "b", (SECTION, SECTION), E7_CORR), _p("d", "d", (SECTION, SECTION), E7_CORR)),
    ("worse|up", "腐食", _p("d", "b", (SECTION, SECTION), E7_CORR), _p("b", "d", (SECTION, SECTION), E7_CORR)),
    ("worse|up", "腐食", _p("d", "b", (SECTION, SECTION), E7_CORR), _p("b", "d", (SECTION, SECTION), E7_CORR)),
    ("same|flat", "ひびわれ", _p("c", "c", (None, None), {}), _p("c", "c", (None, None), {})),
    ("same|flat", "防食機能の劣化", _p("c", "c", (COAT, COAT), E7_COAT), _p("d", "c", (COAT, COAT), E7_COAT)),
]  # fmt: skip
PHOTO_SIZES = {"same|flat": 300, "worse|up": 30}


def _photo_world(cohort: str = "kanto", start: int = 0) -> tuple[list[dict], dict[str, list]]:
    key, answers = [], {}
    for n, (cell, damage_type, prev, cur) in enumerate(PHOTO_WORLD, start=start + 1):
        item_id, fip = f"C{n:04d}", n % 2 == 0
        key.append({"item_id": item_id, "kind": "cross", "damage": f"x{n}", "cell": cell,
                    "first_is_previous": fip, "cohort": cohort, "stratum_size": PHOTO_SIZES[cell],
                    "damage_type": damage_type, "cluster": f"s{n % 3}", "previous": f"h{n}",
                    "current": f"r{n}", "delta_v": cur[2] - prev[2],
                    "recorded_grades": {"previous": prev[1], "current": cur[1]},
                    "visible_severity": {"previous": prev[2], "current": cur[2]},
                    "rater_answers": {"previous": prev[4], "current": cur[4]}})  # fmt: skip
        one, two = (prev, cur) if fip else (cur, prev)  # photograph 1 and photograph 2
        answers[item_id] = [
            (r, ChangeAnswer(item_id, "同程度", one[0][i], two[0][i], None, True, "同じ場所", None,
                             one[3][i], two[3][i]))
            for i, r in enumerate(("R1", "R2"))
        ]  # fmt: skip
    return key, answers


def test_one_photograph_grades_and_the_corrosion_coating_boundary() -> None:
    key, answers = _photo_world()
    report = analyse(key, answers, PHOTO_SIZES, {}, n_boot=20)
    single = report["single_photo"]
    corrosion = [(cell, p) for cell, t, *photos in PHOTO_WORLD if t == "腐食" for p in photos]
    g = single["grades"]
    assert (
        single["photographs"] == 2 * len(PHOTO_WORLD) and g["photographs"] == len(corrosion) == 24
    )
    assert g["inter_rater"]["pairs"] == 24 and math.isclose(g["inter_rater"]["exact"], 23 / 24)
    assert math.isclose(g["inter_rater"]["alpha_ordinal"],
                        krippendorff_alpha([list(p[0]) for _, p in corrosion], levels=DEGREES))  # fmt: skip
    assert g["same_photographs"] == 23  # one photograph's two grades tie
    expert = g["by_expert_grade"]
    assert {k: v["mean"] for k, v in expert["mean_severity"].items()} == pytest.approx(SEV)
    assert {k: v["photographs"] for k, v in expert["mean_severity"].items()} == {
        "b": 8, "c": 4, "d": 7, "e": 4}  # fmt: skip
    assert all(expert["auroc"][pair]["estimate"] == 1.0 for pair in ("b-c", "c-d", "d-e", "b-d"))
    recorded = g["by_recorded_grade"]
    assert recorded["auroc"]["b-d"]["estimate"] == 0.5  # the record's grade does not follow E7
    flat = [p[2] for cell, p in corrosion if cell == "same|flat" and p[0][0] == p[0][1]]
    assert math.isclose(recorded["mean_severity"]["c"]["mean"], float(np.mean(flat)))
    gold = [p[1] for _, p in corrosion for _ in p[0]]
    said = [x for _, p in corrosion for x in p[0]]
    exact = float(np.mean([a == b for a, b in zip(gold, said, strict=True)]))
    assert math.isclose(g["record_agreement"]["answers"]["exact"], exact)
    assert g["record_agreement"]["answers"]["ratings"] == 48
    b = single["boundary"]["corrosion"]
    assert b["photographs"] == 24 and b["decided"] == 22  # a tie and two 判断できない left out
    w_flat, w_up = 300 / 14, 30 / 8  # N_h / m_h over the photographs with a majority
    total = 14 * w_flat + 8 * w_up
    assert math.isclose(b["experts_weighted"]["coating_only"], 5 * w_flat / total)
    assert math.isclose(b["experts_weighted"]["corrosion"], (7 * w_flat + 8 * w_up) / total)
    assert math.isclose(b["experts_weighted"]["neither"], 2 * w_flat / total)
    assert math.isclose(b["experts_unweighted"]["coating_only"], 5 / 22)
    assert math.isclose(b["rater_coating_share"], w_flat * (4 * 6 / 9 + 4 / 9) / total)
    experts = ["coating_only"] * 5 + ["corrosion"] * 15
    rater = ["coating_only"] * 3 + ["corrosion"] + ["coating_only"] + ["corrosion"] * 15
    assert b["kappa_n"] == 20 and math.isclose(b["kappa"], cohen_kappa(experts, rater))
    codes = {SECTION: "corrosion", COAT: "coating_only", NEITHER: "neither"}
    units = [[codes.get(x) for x in p[3]] for _, p in corrosion]
    assert math.isclose(b["alpha_nominal"], krippendorff_alpha(units))
    assert b["answers"]["unclear"] == 2 and b["answers"]["coating_only"] == 11
    assert b["photographs"] == b["distinct_photographs"] == 24
    # the old answers: 板厚減少等を伴う腐食 reads as d・e, so b・c stays empty
    assert b["subanswers"] == {
        "coating_only": 11,
        "corrosion_deep": 30,
        "neither": 4,
        "unclear": 2,
    }
    sub = b["experts_subweighted"]
    assert math.isclose(sub["corrosion_deep"], b["experts_weighted"]["corrosion"])
    assert sub["corrosion_surface"] == 0.0
    assert math.isclose(sub["coating_only"], b["experts_weighted"]["coating_only"])
    assert math.isclose(sub["neither"], b["experts_weighted"]["neither"])
    coating = single["boundary"]["coating"]
    assert coating["decided"] == 2 and coating["experts_weighted"]["coating_only"] == 1.0
    # Chubu's photographs are counted in Chubu's block only
    c_key, c_answers = _photo_world("chubu", start=100)
    both = analyse([*key, *c_key], {**answers, **c_answers}, PHOTO_SIZES, {}, n_boot=20)
    assert json.dumps(both["single_photo"], sort_keys=True) == json.dumps(single, sort_keys=True)
    assert both["by_cohort"]["chubu"]["single_photo"]["grades"]["photographs"] == 24
    assert "Q6/Q7 coating only" in render(both)


def test_q6_q7_from_the_returned_workbooks_reach_the_boundary(tmp_path: Path) -> None:
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(photo)
    returned = tmp_path / "returned"
    returned.mkdir()
    rows = [ChangeItem("C0001", photo, photo, "腐食\n主桁（鋼）", boundary=True),
            ChangeItem("C0002", photo, photo, "ひびわれ\n床版")]  # fmt: skip
    for rater, (q6, q7) in (("R1", (NEW_COAT, NEW_SURFACE)), ("R2", (COAT, NEW_DEEP))):
        path = build_change_workbook(rows, returned / f"{rater}_01.xlsx", title="t")
        wb = load_workbook(path)
        ws = wb["評価"]
        ws["E2"], ws["F2"], ws["G2"], ws["J2"], ws["K2"] = "写真 1", "c", "d", q6, q7
        ws["E3"], ws["F3"], ws["G3"] = "同程度", "b", "b"
        wb.save(path)
    answers, _ = read_answers(returned)
    key = [{"item_id": "C0001", "kind": "cross", "damage": "x1", "cell": "same|flat",
            "first_is_previous": False, "damage_type": "腐食", "stratum_size": 100,
            "previous": "h1", "current": "r1",
            "recorded_grades": {"previous": "c", "current": "c"}},
           {"item_id": "C0002", "kind": "cross", "damage": "x2", "cell": "same|flat",
            "first_is_previous": True, "damage_type": "ひびわれ", "stratum_size": 100}]  # fmt: skip
    report = analyse(key, answers, {"same|flat": 100}, {}, n_boot=10)
    b = report["single_photo"]["boundary"]["corrosion"]
    assert b["answers"] == {"coating_only": 2, "corrosion": 2} and b["decided"] == 2
    assert b["subanswers"] == {"coating_only": 2, "corrosion_deep": 1, "corrosion_surface": 1}
    # photograph 1 is the current one here: the current photograph is the coating-only one
    assert math.isclose(b["experts_weighted"]["coating_only"], 0.5)
    assert b["experts_subweighted"] == pytest.approx(
        {"corrosion_deep": 0.25, "corrosion_surface": 0.25, "coating_only": 0.5, "neither": 0.0})  # fmt: skip
    assert report["single_photo"]["boundary"]["coating"]["photographs"] == 0


# --- 2026-12-08: the bootstrap's floor, cell-by-type weights, joint sites, ties, Q6/Q7 per side ----


def _rated(n: int, cell: str, size: int, damage_type: str, said: tuple, delta: float | None = None,
           **extra: Any) -> tuple[dict[str, Any], list]:  # fmt: skip
    """One cross item and its ratings: ``said`` the direction each rater gives (None: 判断できない)."""
    item_id, fip = f"C{n:04d}", n % 2 == 0
    key = {"item_id": item_id, "kind": "cross", "damage": f"d{n}", "cell": cell,
           "first_is_previous": fip, "cohort": "kanto", "stratum_size": size,
           "damage_type": damage_type, "cluster": f"s{n}", **extra}  # fmt: skip
    if delta is not None:
        key["delta_v"] = delta
    ratings = [(f"R{i + 1}", ChangeAnswer(item_id, _q1(d, fip) if d else "判断できない", "c", "c", None,
                                          d is not None))
               for i, d in enumerate(said)]  # fmt: skip
    return key, ratings


def _build(rows: list[tuple]) -> tuple[list[dict[str, Any]], dict[str, list]]:
    """rows: (cell, size, damage type, said, delta, count[, extra])."""
    key, answers, n = [], {}, 0
    for cell, size, damage_type, said, delta, count, *extra in rows:
        for _ in range(count):
            n += 1
            k, r = _rated(n, cell, size, damage_type, said, delta, **(extra[0] if extra else {}))
            key.append(k)
            answers[k["item_id"]] = r
    return key, answers


def test_the_validity_bootstrap_needs_ten_items_a_side_in_every_replicate() -> None:
    # same|up: 10 worse and 10 same, a site each, so a replicate draws Bin(20, 1/2) worse items
    world = {"same|flat": (500, [(SAME, 0.0, 12)]),
             "same|up": (40, [(WORSE, 0.5, 10), (SAME, 0.55, 10)])}  # fmt: skip
    key, answers, _ = _cross_world(world, cluster=lambda n, cell: f"site-{n}")
    for i, k in enumerate(key):
        k["delta_v"] += 0.01 * (i % 7)  # spread, so the replicates' AUROCs differ
    sizes = {cell: size for cell, (size, _) in world.items()}
    cross = load_items(key, answers)
    arrays = CrossArrays.of(cross, sizes, {})
    full = arrays.values(np.arange(len(cross)), minimum=MIN_AUROC)["all"]["auroc_worse"]
    assert math.isfinite(full)  # 10 a side: reported
    rng = np.random.default_rng(0)
    strict, loose = [], []
    for _ in range(200):
        idx = arrays.within_cells(rng)
        strict.append(arrays.values(idx, minimum=MIN_AUROC)["all"]["auroc_worse"])
        loose.append(arrays.values(idx, minimum=1)["all"]["auroc_worse"])
    assert np.isnan(strict).sum() > 40 and not np.isnan(loose).any()
    assert validity(cross, sizes, {}, 200)["all"]["auroc_worse"] == interval(
        full, np.array(strict)
    )
    # one worse item against the same: 1.0 with a floor of 1, not reported with the registered 10
    flat_same = np.flatnonzero((arrays.majority == 1) & (arrays.delta < 0.2))
    one = np.array([*flat_same, int(np.flatnonzero(arrays.majority == 0)[0])])
    assert math.isclose(arrays.values(one, minimum=1)["all"]["auroc_worse"], 1.0)  # a spike
    assert math.isnan(arrays.values(one, minimum=MIN_AUROC)["all"]["auroc_worse"])


TYPED = [  # same|flat: corrosion is half 判断できない; same|up: every item decisive
    ("same|flat", 1000, "ひびわれ", (SAME, SAME), 0.0, 10),
    ("same|flat", 1000, "腐食", (WORSE, WORSE), 0.1, 5),
    ("same|flat", 1000, "腐食", (None, None), 0.0, 5),
    ("same|up", 100, "腐食", (SAME, SAME), 0.6, 10),
    ("same|up", 100, "ひびわれ", (WORSE, WORSE), 0.8, 10),
]


def test_each_type_carries_its_own_nonresponse_and_population() -> None:
    key, answers = _build(TYPED)
    sizes = {"same|flat": 1000, "same|up": 100}
    report = analyse(key, answers, sizes, {}, n_boot=50)
    by_type = report["by_type"]
    # every item: N_h / m_h as before, and the same as the registered estimate
    assert math.isclose(by_type["all"]["E1"]["estimate"], (1000 * 5 / 15 + 100 * 10 / 20) / 1100)
    assert math.isclose(by_type["all"]["E1"]["estimate"], report["estimates"]["E1"]["estimate"])
    # corrosion: same|flat stands for N_h n_ht / n_h = 500 damages, carried by its 5 decisive items
    # (weight 100 each, not the cell's 1000 / 15); same|up for 50, carried by 10 (weight 5)
    assert math.isclose(by_type["corrosion"]["E1"]["estimate"], 500 / 550)
    assert math.isclose(by_type["cracking"]["E1"]["estimate"], 50 / 550)
    old = (5 * 1000 / 15) / (5 * 1000 / 15 + 10 * 100 / 20)  # one weight per cell over both types
    assert abs(by_type["corrosion"]["E1"]["estimate"] - old) > 0.03
    # kappa_IPW of corrosion on its population: 500 flat seen worse, 50 up seen the same
    population = [(SAME, WORSE)] * 500 + [(WORSE, SAME)] * 50
    assert math.isclose(by_type["corrosion"]["kappa_ipw"]["estimate"],
                        cohen_kappa([a for a, _ in population], [b for _, b in population]))  # fmt: skip
    assert by_type["corrosion"]["cell_type_sizes"] == {}
    # with the key's N_{h,t} (first phase), those replace the estimated populations
    known = {("same|flat", "腐食"): 800, ("same|flat", "ひびわれ"): 200, ("same|up", "腐食"): 20,
             ("same|up", "ひびわれ"): 80}  # fmt: skip
    for k in key:
        k["stratum_type_size"] = known[(k["cell"], k["damage_type"])]
    typed = analyse(key, answers, sizes, {}, n_boot=50)
    assert math.isclose(typed["by_type"]["corrosion"]["E1"]["estimate"], 800 / 820)
    assert math.isclose(typed["by_type"]["cracking"]["E1"]["estimate"], 80 / 280)
    assert typed["by_type"]["corrosion"]["cell_type_sizes"] == {"same|flat": 800, "same|up": 20}
    for k in ("estimates", "tests", "theta"):  # the registered estimates do not move
        assert json.dumps(typed[k], sort_keys=True) == json.dumps(report[k], sort_keys=True)
    assert typed["by_type"]["all"]["E1"] == report["by_type"]["all"]["E1"]


def test_the_joint_site_bootstrap_keeps_a_site_together_across_cells() -> None:
    # 10 sites, each with two items in both cells; sites 0-4 seen worse everywhere, 5-9 the same
    rows = [(cell, 1000, "腐食", (WORSE, WORSE) if site < 5 else (SAME, SAME), 0.1 * site, 2,
             {"cluster": f"site{site}"})
            for site in range(10) for cell in ("same|flat", "same|up")]  # fmt: skip
    key, answers = _build(rows)
    sizes = {"same|flat": 1000, "same|up": 1000}
    arrays = CrossArrays.of(load_items(key, answers), sizes, {})
    site_of = np.array([int(k["cluster"][4:]) for k in key])
    rng = np.random.default_rng(1)
    for _ in range(20):
        drawn = np.bincount(arrays.joint_sites(rng), minlength=len(key))
        assert all(len(set(drawn[site_of == s])) == 1 for s in range(10))  # a site moves as one
    within = [np.bincount(arrays.within_cells(rng), minlength=len(key)) for _ in range(20)]
    assert any(len(set(c[site_of == s])) > 1 for c in within for s in range(10))
    report = analyse(key, answers, sizes, {}, n_boot=1000)
    v = report["validity"]
    joint = v["joint_site_bootstrap"]
    assert set(VALIDITY) <= set(joint) and joint["sites"] == 10
    assert joint["replicates_missing_a_cell"] == 0.0
    for k in ("E1", "kappa_ipw", "corr_delta_human_ipw"):
        assert joint[k]["estimate"] == v[k]["estimate"]
    # the site's pull on both cells adds up in the joint draw, and cancels in part within cells
    width = {
        name: b["E1"]["high"] - b["E1"]["low"] for name, b in (("joint", joint), ("within", v))
    }
    assert width["joint"] > 1.2 * width["within"]
    assert "joint_site_bootstrap" in report["by_type"]["corrosion"]
    assert "joint sites" in render(report)


TIES = [  # (said by R1 and R2, delta_v, items): S_human = (worse - better) / decisive
    ("same|flat", 200, "腐食", (SAME, SAME), 0.0, 6),  # S 0
    ("same|flat", 200, "腐食", (WORSE, BETTER), 0.1, 4),  # S 0, no majority
    ("same|flat", 200, "腐食", (WORSE, SAME), 0.3, 4),  # S +0.5, no majority
    ("same|flat", 200, "腐食", (WORSE, WORSE), 0.5, 6),  # S +1
    ("same|up", 20, "腐食", (WORSE, WORSE), 0.7, 5),
    ("same|up", 20, "腐食", (SAME, SAME), 0.6, 5),
]


def test_the_ties_kept_score_counts_the_one_one_splits() -> None:
    key, answers = _build(TIES)
    sizes = {"same|flat": 200, "same|up": 20}
    v = analyse(key, answers, sizes, {}, n_boot=200)["validity"]
    # the population: every item decisive, weights N_h / n_h = 10 (flat) and 2 (up)
    delta, score, reps = [], [], []
    for cell, size, _, said, d, count in TIES:
        s = (said.count(WORSE) - said.count(BETTER)) / len(said)
        for _ in range(count):
            delta.append(d)
            score.append(s)
            reps.append(size // (20 if cell == "same|flat" else 10))
    delta, score = np.array(delta), np.array(score)
    pop_delta, pop_score = np.repeat(delta, reps), np.repeat(score, reps)
    assert math.isclose(v["auroc_worse_tie_inclusive"]["estimate"],
                        auroc(pop_delta[pop_score > 0], pop_delta[pop_score == 0]))  # fmt: skip
    assert math.isclose(v["auroc_worse_tie_inclusive_unweighted"]["estimate"],
                        auroc(delta[score > 0], delta[score == 0]))  # fmt: skip
    assert math.isclose(
        v["corr_delta_human_ipw"]["estimate"], np.corrcoef(pop_delta, pop_score)[0, 1]
    )
    assert v["auroc_worse_tie_inclusive_n"] == {"positive": 15, "same": 15, "reported": True}
    assert v["corr_delta_human_n"] == 30
    for k in ("auroc_worse_tie_inclusive", "corr_delta_human_ipw"):
        assert v[k]["low"] <= v[k]["estimate"] <= v[k]["high"]
    # the majority AUROC leaves the 8 split items out: 11 worse against 11 the same
    assert v["auroc_worse_n"] == {"positive": 11, "same": 11, "reported": True}
    majority = [(d, s) for d, s in zip(delta, score, strict=True) if s in (0.0, 1.0)]
    majority = majority[:6] + majority[10:]  # the worse-better splits (S 0) have no majority
    w = np.array([200 / 12] * 12 + [2.0] * 10)
    d_m, s_m = np.array([d for d, _ in majority]), np.array([s for _, s in majority])
    assert math.isclose(v["auroc_worse"]["estimate"],
                        weighted_auroc(d_m[s_m == 1], w[s_m == 1], d_m[s_m == 0], w[s_m == 0]))  # fmt: skip
    # the criterion still reads AUROC_worse and kappa_IPW only
    block = {**v, "auroc_worse": {**v["auroc_worse"], "low": 0.5},
             "kappa_ipw": {**v["kappa_ipw"], "low": 0.1},
             "auroc_worse_tie_inclusive": {**v["auroc_worse_tie_inclusive"], "low": 0.99}}  # fmt: skip
    assert substantive(block, True) is False
    # under ten a side: not reported
    few, few_answers = _build(TIES[1:4])  # 4 with S 0
    w_few = analyse(few, few_answers, {"same|flat": 200}, {}, n_boot=20)["validity"]
    assert w_few["auroc_worse_tie_inclusive_n"]["reported"] is False
    assert math.isnan(w_few["auroc_worse_tie_inclusive"]["estimate"])


def _shared_photo_key() -> tuple[list[dict[str, Any]], dict[str, list]]:
    """Two items in different cells show one previous photograph (h-shared), each answered in its
    own way; E7 read it once."""
    plan = [  # cell, N_h, Q6/Q7 of the previous photograph, of the current one
        ("x", "same|flat", 300, (NEW_COAT, NEW_COAT), (NEW_SURFACE, NEW_SURFACE)),
        ("y", "worse|up", 30, (NEW_DEEP, NEW_DEEP), (NEW_DEEP, NEW_SURFACE)),
    ]
    key, answers = [], {}
    for n, (tag, cell, size, prev, cur) in enumerate(plan, start=1):
        item_id, fip = f"C{n:04d}", n % 2 == 0
        key.append({"item_id": item_id, "kind": "cross", "damage": tag, "cell": cell,
                    "first_is_previous": fip, "stratum_size": size, "damage_type": "腐食",
                    "previous": "h-shared", "current": f"r{tag}",
                    "rater_answers": {"previous": {"防食機能の劣化": 6, "腐食": 3},
                                      "current": {"腐食": 9}}})  # fmt: skip
        one, two = (prev, cur) if fip else (cur, prev)
        answers[item_id] = [(r, ChangeAnswer(item_id, "同程度", "c", "c", None, True, "同じ場所", None,
                                             one[i], two[i])) for i, r in enumerate(("R1", "R2"))]  # fmt: skip
    return key, answers


def test_q6_q7_are_read_per_item_and_side_whatever_the_order() -> None:
    key, answers = _shared_photo_key()
    sizes = {"same|flat": 300, "worse|up": 30}
    b = analyse(key, answers, sizes, {}, n_boot=10)["single_photo"]["boundary"]["corrosion"]
    assert b["photographs"] == 4 and b["distinct_photographs"] == 3 and b["decided"] == 4
    w_flat, w_up = 300 / 2, 30 / 2  # each item-side in its own cell, two decided in each
    total = 2 * w_flat + 2 * w_up
    assert math.isclose(b["experts_weighted"]["coating_only"], w_flat / total)
    assert math.isclose(b["experts_weighted"]["corrosion"], (w_flat + 2 * w_up) / total)
    sub = b["experts_subweighted"]
    assert math.isclose(sub["corrosion_deep"], (w_up + 0.5 * w_up) / total)  # d・e and a split
    assert math.isclose(sub["corrosion_surface"], (w_flat + 0.5 * w_up) / total)
    assert math.isclose(
        sub["corrosion_deep"] + sub["corrosion_surface"], b["experts_weighted"]["corrosion"]
    )
    assert b["answers"] == {"coating_only": 2, "corrosion": 6}
    assert b["subanswers"] == {"coating_only": 2, "corrosion_deep": 3, "corrosion_surface": 3}
    assert math.isclose(b["rater_coating_share"], (w_flat + w_up) * 6 / 9 / total)
    assert b["kappa_n"] == 4  # E7 says coating on the shared photograph in both items
    # the same answers in every order of the items (and of the key)
    expected = json.dumps(b, sort_keys=True)
    flipped = analyse(list(reversed(key)), answers, sizes, {}, n_boot=10)
    assert json.dumps(flipped["single_photo"]["boundary"]["corrosion"], sort_keys=True) == expected
    cross = load_items(key, answers)
    for order in (cross, cross[::-1]):
        assert (
            json.dumps(boundary(item_sides(order, {}), sizes, "腐食"), sort_keys=True) == expected
        )
