"""cgm_ml.eval.flagship_round2_extras on made-up data only (no dataset is read)."""

import gzip
import json
import math
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.schema import Progression
from alg.core.inspection_record.splits import salted_digest
from cgm_ml.eval import audit_strata, spread_vs_photos, visible_shares
from cgm_ml.eval import flagship_round2_extras as fx
from cgm_ml.eval.audit_strata import (
    CHUBU_UNFILTERED,
    auroc,
    refuse_unfiltered_chubu,
    stratified_auroc,
)
from cgm_ml.eval.panel_forecast import OFFICE_FIXED_SD, oracle_intercepts, random_intercept_sd
from cgm_ml.eval.region_contrast import stratified_bootstrap, within_region_auroc
from cgm_ml.eval.registry_score import later_state
from cgm_ml.eval.spread_vs_photos import baseline


def _row(change: str, unit: str, area: str = "R", damage_type: str = "腐食", g0: str = "b",
         g1: str | None = None, **extra: Any) -> dict[str, Any]:  # fmt: skip
    if g1 is None:
        g1 = {"worse": "c", "better": "a"}.get(change, g0)
    return {"change": change, "unit": unit, "area": area, "damage_type": damage_type,
            "g0": g0, "g1": g1, "office": extra.pop("office", "o1"), **extra}  # fmt: skip


def _random_cohort(seed: int = 0, regions: tuple[str, ...] = ("R1", "R2", "R3")
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:  # fmt: skip
    rng = np.random.default_rng(seed)
    change, delta, region, units = [], [], [], []
    for a in regions:
        for u in range(6):
            for _ in range(15):
                c = str(rng.choice(["worse", "same", "better"], p=[0.25, 0.55, 0.2]))
                change.append(c)
                delta.append(round(float(rng.normal({"worse": 0.2, "same": 0.0,
                                                     "better": -0.3}[c], 0.3)), 1))  # fmt: skip
                region.append(a)
                units.append(f"{a}-u{u}")
    return np.array(change), np.array(delta), np.array(region), units


# --- the bootstrap and the weighted AUROCs ---------------------------------------------------


def test_replicates_match_stratified_bootstrap() -> None:
    change, delta, region, units = _random_cohort()
    everyone = np.ones(len(change), dtype=bool)
    expected = stratified_bootstrap(units, list(region),
                                    within_region_auroc(change, delta, everyone, region), 200,
                                    null=0.5)  # fmt: skip
    strata = fx.Strata.build(delta, change == "worse", change == "same", region)
    full, draws = fx.bootstrap(strata.combined, units, list(region), 200)
    got = fx.interval(full[0], draws[:, 0], 0.5)
    assert got == pytest.approx(expected, abs=1e-12)


def test_weighted_auroc_is_the_auroc_of_repeated_rows() -> None:
    rng = np.random.default_rng(1)
    pos = rng.integers(0, 5, 30).astype(float)
    con = rng.integers(0, 4, 50).astype(float)
    f = fx.WeightedAUROC(pos, con)
    assert f(np.ones(30), np.ones(50))[0] == pytest.approx(auroc(pos, con))
    wp, wc = rng.integers(0, 4, 30).astype(float), rng.integers(0, 4, 50).astype(float)
    repeated = roc_auc_score(np.r_[np.ones(int(wp.sum())), np.zeros(int(wc.sum()))],
                             np.r_[np.repeat(pos, wp.astype(int)), np.repeat(con, wc.astype(int))])  # fmt: skip
    value, n_p, n_c = f(wp, wc)
    assert value == pytest.approx(repeated)
    assert (n_p, n_c) == (wp.sum(), wc.sum())
    assert math.isnan(f(np.zeros(30), wc)[0])


def test_strata_match_audit_strata_on_resampled_rows() -> None:
    change, delta, region, _ = _random_cohort(seed=2)
    g0 = np.array(["b", "c"] * (len(change) // 2))
    strata = np.array([f"{a}|{g}" for a, g in zip(region, g0, strict=True)])
    worse, same = change == "worse", change == "same"
    ours = fx.Strata.build(delta, worse, same, strata)
    theirs = stratified_auroc(delta, worse, same, strata)
    rng = np.random.default_rng(3)
    for _ in range(5):
        idx = rng.integers(0, len(change), len(change))
        w = np.bincount(idx, minlength=len(change)).astype(float)
        assert ours.combined(w) == pytest.approx(theirs(idx))


# --- 1. regions combined ---------------------------------------------------------------------


def _three_regions() -> fx.Damages:
    rows, delta = [], []
    spec = {"A": (40, 1.0), "B": (16, 0.0), "C": (6, -1.0)}  # worse count, worse visible change
    for a, (n_worse, d) in spec.items():
        for k in range(n_worse):
            rows.append(_row("worse", f"{a}{k % 4}", a, "ひびわれ"))
            delta.append(d)
        for k in range(100):
            rows.append(_row("same", f"{a}{k % 4}", a, "ひびわれ"))
            delta.append(0.0)
    return fx.Damages.of(rows, delta)


def test_regions_combined_three_ways() -> None:
    d = _three_regions()
    out = fx.reweighted_regions(d, {"A": 100, "B": 300, "C": 1000}, ["A"], n_boot=20)
    c = out["cracking_worsening"]
    w = {"A": 40 * 100 / 141, "B": 16 * 100 / 117, "C": 6 * 100 / 107}
    auc = {"A": 1.0, "B": 0.5, "C": 0.0}
    ve = sum(w[a] * auc[a] for a in w) / sum(w.values())
    assert c["van_elteren"]["estimate"] == pytest.approx(ve)
    assert c["equal_region"]["estimate"] == pytest.approx(0.75)  # A and B have >= 15
    assert c["equal_region_min5"]["estimate"] == pytest.approx(0.5)
    assert c["bridge_population_weighted"]["estimate"] == pytest.approx((100 + 150) / 400)
    assert c["bridge_population_weighted_min5"]["estimate"] == pytest.approx(250 / 1400)
    assert c["equal_region_minus_van_elteren"]["estimate"] == pytest.approx(0.75 - ve)
    assert c["eligible_regions"] == ["A", "B"]
    assert c["regions"]["C"]["positives"] == 6 and not c["regions"]["C"]["eligible"]
    assert c["high_van_elteren"]["estimate"] == pytest.approx(1.0)
    low = (w["B"] * 0.5) / (w["B"] + w["C"])
    assert c["low_van_elteren"]["estimate"] == pytest.approx(low)
    assert c["high_minus_low_equal_region"]["estimate"] == pytest.approx(0.5)
    assert math.isnan(out["repair"]["van_elteren"]["estimate"])  # nothing recorded better
    assert out["corrosion_worsening"]["regions"] == {}


def test_print_rates_and_population(tmp_path: Path) -> None:
    selection = {"shares": {"all": {"A|same": {"printed_share": 0.3},
                                    "B|same": {"printed_share": 0.05},
                                    "all|same": {"printed_share": 0.1},
                                    "A|worse": {"printed_share": 0.9}}}}  # fmt: skip
    rates, high, _ = fx.print_rates(selection)
    assert rates == {"A": 0.3, "B": 0.05}
    assert high == ["A"]
    assert fx.print_rates(None)[1] == list(fx.HIGH_PRINT)
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"areas": {"A": {"bridges_2024": 12, "chosen": ["x"]},
                                          "B": {"bridges_2024": 7}}}))  # fmt: skip
    d = fx.Damages.of([_row("same", "u", "A", bridge="b1"), _row("same", "u", "A", bridge="b2")],
                      [0.0, 0.0])  # fmt: skip
    assert fx.region_population(path, "bridges_2024", d)[0] == {"A": 12.0, "B": 7.0}
    pop, source = fx.region_population(tmp_path / "missing.json", "listed", d)
    assert pop == {"A": 2.0} and "fallback" in source


# --- 2. inverse-probability weights ----------------------------------------------------------


def test_ipw_recovers_the_population_auroc() -> None:
    # population strata (change, previous grade): values and the share printed (1 / repeats)
    population = {("worse", "b"): ([1.0, 2.0, 3.0], 0.5), ("worse", "d"): ([2.5, 0.5], 0.25),
                  ("same", "b"): ([0.0, 1.5, 2.0], 0.2), ("same", "d"): ([3.0, 4.0], 1.0)}  # fmt: skip
    rows, delta, full_y, full_x = [], [], [], []
    shares: dict[str, Any] = {"corrosion": {}}
    for (change, g0), (values, p) in population.items():
        for k, v in enumerate(values):
            rows.append(_row(change, f"u{k}", "R", "腐食", g0))
            delta.append(v)
            full_y += [change == "worse"] * round(1 / p)
            full_x += [v] * round(1 / p)
        grades = shares["corrosion"].setdefault(f"R|{change}|by_previous_grade", {})
        grades[g0] = {"paired_share": p}
        shares["corrosion"][f"R|{change}"] = {"paired_share": 0.5}
    d = fx.Damages.of(rows, delta)
    result = fx.ipw_selection(d, shares, n_boot=20)
    out = result["corrosion"]
    target = roc_auc_score(np.array(full_y, dtype=int), np.array(full_x))
    assert out["pooled"]["ipw_region_change_grade"]["estimate"] == pytest.approx(target)
    plain = roc_auc_score(np.array([r["change"] == "worse" for r in rows], dtype=int), delta)
    assert out["pooled"]["unweighted"]["estimate"] == pytest.approx(plain)
    # p_rc is the same for both sides here: it changes nothing within one region
    assert out["pooled"]["ipw_region_change"]["estimate"] == pytest.approx(plain)
    strata = np.array([f"R|{r['g0']}" for r in rows])
    by_grade = stratified_auroc(np.array(delta), d.change == "worse", d.change == "same", strata)
    assert out["within_region_grade"]["unweighted"]["estimate"] == pytest.approx(
        by_grade(np.arange(len(rows)))
    )
    assert out["p_rcg_from_p_rc"] == 0
    assert result["cracking"]["pairs"] == 0  # no cracking here: reported empty, no failure


def test_selection_probabilities_fall_back_and_floor() -> None:
    shares = {"corrosion": {"R|worse": {"paired_share": 0.4},
                            "R|worse|by_previous_grade": {"b": {"paired_share": 0.001}}}}  # fmt: skip
    rows = [_row("worse", "u", g0="b"), _row("worse", "u", g0="c"), _row("same", "u", g0="b")]
    p_rc, p_rcg, fallback = fx.selection_probabilities(rows, shares)
    assert p_rc[:2] == pytest.approx([0.4, 0.4]) and math.isnan(p_rc[2])
    assert p_rcg[0] == pytest.approx(0.001) and p_rcg[1] == pytest.approx(0.4)
    assert fallback == 2  # c has no grade stratum (falls back to p_rc); same has none at all
    assert fx.ipw_weights(p_rcg) == pytest.approx([100.0, 2.5, 0.0])


# --- 3. transitions and clean unchanged damages ----------------------------------------------


def test_corrosion_transitions_including_c_to_d() -> None:
    rows, delta = [], []
    for g0 in "bcd":
        for k in range(20):
            rows.append(_row("same", f"u{k % 5}", g0=g0))
            delta.append(0.0)
    for (g0, g1), d in {("c", "d"): 0.5, ("b", "c"): 0.0, ("d", "e"): -0.5}.items():
        for k in range(10):
            rows.append(_row("worse", f"u{k % 5}", g0=g0, g1=g1))
            delta.append(d)
    out = fx.transitions(fx.Damages.of(rows, delta), n_boot=20)
    assert out["c_to_d"]["kind"] == "one step: depth up, extent down"
    assert out["c_to_d"]["auroc"]["estimate"] == pytest.approx(1.0)
    assert out["c_to_d"]["difference"]["estimate"] == pytest.approx(0.5)
    assert out["c_to_d"]["unchanged_in_strata"] == 20
    assert out["b_to_c"]["auroc"]["estimate"] == pytest.approx(0.5)
    assert out["d_to_e"]["auroc"]["estimate"] == pytest.approx(0.0)
    assert out["d_to_e"]["mean_visible_change"]["estimate"] == pytest.approx(-0.5)
    assert out["b_to_e"] == {"kind": "depth and extent, three steps", "worse": 0}
    assert out["unchanged_by_previous_grade"]["c"]["damages"] == 20


def test_clean_unchanged_lifts_the_auroc_when_stated_progression_shows() -> None:
    rows, delta = [], []
    for k in range(20):
        rows.append(_row("worse", f"u{k % 5}", progression="progressed"))
        delta.append(1.0)
    for k in range(40):
        rows.append(_row("same", f"u{k % 5}", progression="no_change"))
        delta.append(0.0)
    for k in range(20):  # unchanged grade, but the note says the damage progressed
        rows.append(_row("same", f"u{k % 5}", progression="progressed"))
        delta.append(1.0)
    d = fx.Damages.of(rows, delta)
    stated, known = fx.stated_from_labels(rows)
    assert stated.sum() == 40 and known.all()  # the worse rows say it too; only unchanged count
    out = fx.clean_unchanged(d, stated, known, n_boot=20)["corrosion"]
    assert out["worse_vs_unchanged"]["estimate"] == pytest.approx((40 + 10) / 60)
    assert out["worse_vs_clean_unchanged"]["estimate"] == pytest.approx(1.0)
    assert out["clean_minus_all"]["estimate"] == pytest.approx(1.0 - 50 / 60)
    assert out["stating_vs_clean_unchanged"]["estimate"] == pytest.approx(1.0)
    assert out["share_stating"] == pytest.approx(20 / 60)


def test_memo_labels_read_the_current_part_only() -> None:
    assert Progression.PROGRESSED in fx.memo_labels("前回点検時より腐食の進行が見られる。")
    assert fx.memo_labels("【進行なし】") == frozenset({Progression.NO_CHANGE})
    assert fx.memo_labels("塗装の剥がれが見られる。") == frozenset()
    memo = "【前回点検(H31)記載内容】\n損傷の進行あり\n【今回点検(R6)記載内容】\n腐食が見られる。"
    assert Progression.PROGRESSED not in fx.memo_labels(memo, 2024)
    assert Progression.REPAIRED in fx.memo_labels("補修済み。")


def test_block_memos_and_stated_progression() -> None:
    def block(element: str, memo: str, previous: bool = False) -> dict[str, Any]:
        return {"bridge": "F1", "span": "1", "member": "主桁", "element_no": element,
                "damage_type": "腐食", "memo": memo,
                "previous_no": "3" if previous else None}  # fmt: skip

    blocks = [block("0101", "腐食の進行が見られる。"), block("0101", "腐食の進行が見られる。"),
              block("0101", "前回の記載", previous=True), block("0102", "")]  # fmt: skip
    memos = fx.block_memos(blocks, "salt")
    key = salted_digest("salt", "damage", "F1", "1", "主桁", "0101", "腐食")[:16]
    assert memos[key] == ["腐食の進行が見られる。"]
    other = salted_digest("salt", "damage", "F1", "1", "主桁", "0102", "腐食")[:16]
    assert memos[other] == []
    rows = [{"damage": key}, {"damage": other}, {"damage": "unknown"}]
    stated, known = fx.stated_from_memos(rows, memos, 2024)
    assert stated.tolist() == [True, False, False]
    assert known.tolist() == [True, True, False]


# --- 4. site spread --------------------------------------------------------------------------


def test_split_half_reliability() -> None:
    rng = np.random.default_rng(4)
    units = [f"s{s}" for s in range(50) for _ in range(8)]
    level = np.repeat(rng.normal(0, 1, 50), 8)
    strong = fx.site_reliability(level + rng.normal(0, 0.1, 400), units, splits=50)
    assert strong["sites"] == 50 and strong["split_half_r"] > 0.9
    assert strong["spearman_brown"] > strong["split_half_r"]
    noise = fx.site_reliability(rng.normal(0, 1, 400), units, splits=50)
    assert abs(noise["split_half_r"]) < 0.25
    few = fx.site_reliability(np.zeros(6), ["a", "a", "a", "b", "b", "b"])
    assert few == {"sites": 0}


def test_fe_logit_weights_are_repeated_rows_and_recover_slopes() -> None:
    rng = np.random.default_rng(5)
    n = 3000
    codes = rng.integers(0, 4, n)
    x = rng.normal(size=(n, 2))
    eta = np.array([-1.0, 0.0, 0.5, 1.0])[codes] + x @ np.array([1.5, -0.5])
    y = (rng.random(n) < expit(eta)).astype(float)
    _, b = fx.fit_fe_logit(y, np.zeros(n), codes, 4, x, ridge=1e-6)
    assert b == pytest.approx([1.5, -0.5], abs=0.2)
    w = rng.integers(0, 3, n).astype(float)
    idx = np.repeat(np.arange(n), w.astype(int))
    a1, b1 = fx.fit_fe_logit(y, np.zeros(n), codes, 4, x, weights=w)
    a2, b2 = fx.fit_fe_logit(y[idx], np.zeros(len(idx)), codes[idx], 4, x[idx])
    assert b1 == pytest.approx(b2, abs=1e-6)
    assert a1 == pytest.approx(a2, abs=1e-6)


def test_baseline_offset_matches_spread_vs_photos() -> None:
    types, g0 = ["t", "t", "t", "u", "u"], ["b", "b", "c", "b", "b"]
    y = np.array([1, 0, 1, 0, 0], dtype=float)
    codes = fx._offset_codes(types, g0)
    assert fx.baseline_offset(y, codes, np.ones(5)) == pytest.approx(logit(baseline(types, g0, y)))


def _site_cohort(seed: int, between: float, within: float, sites: int = 60, per_site: int = 40
                 ) -> fx.Damages:  # fmt: skip
    rng = np.random.default_rng(seed)
    rows, delta = [], []
    for s in range(sites):
        level = rng.normal(0, 0.6)
        intercept = rng.normal(0, 0.3)
        for _ in range(per_site):
            d = level + rng.normal(0, 0.5)
            p = expit(-1.0 + intercept + between * level + within * (d - level))
            rows.append(_row("worse" if rng.random() < p else "same", f"s{s}", "R", "腐食", "b",
                             office=f"o{s % 3}"))  # fmt: skip
            delta.append(d)
    return fx.Damages.of(rows, delta)


def test_mundlak_separates_between_from_within() -> None:
    out = fx.mundlak(_site_cohort(6, between=2.0, within=0.0), n_boot=30)
    assert out["between_site_slope"]["estimate"] > 1.4
    assert abs(out["within_site_slope"]["estimate"]) < 0.3
    assert out["between_minus_within"]["low"] > 0
    assert out["sites"] == 60 and out["offices"] == 3


def test_eb_intercepts_follow_the_site_mean() -> None:
    d = _site_cohort(7, between=1.5, within=0.0)
    out = fx.eb_correlation(d, n_boot=30)
    assert out["tau"] > 0.3
    assert out["sites_with_4"]["pearson"]["estimate"] > 0.4
    assert out["sites_with_4"]["sites"] == 60
    # the same tau as spread_vs_photos's records-only model
    y = (d.change == "worse").astype(np.int64)
    p0 = baseline(list(d.damage_type), list(d.g0), y)
    shifted = oracle_intercepts(y, p0, [str(r["office"]) for r in d.rows],
                                prior_sd=OFFICE_FIXED_SD)  # fmt: skip
    assert out["tau"] == pytest.approx(random_intercept_sd(y, shifted, d.units)["tau"], abs=0.01)


def test_latent_icc() -> None:
    assert fx.latent_icc(math.pi / math.sqrt(3)) == pytest.approx(0.5)
    assert fx.latent_icc(0.0) == 0.0
    assert fx.latent_icc(None) is None


def test_site_spread_runs_per_group() -> None:
    d = _site_cohort(8, between=1.0, within=0.5, sites=20, per_site=12)
    out = fx.site_spread(d, n_boot=5, splits=10)
    assert set(out) == {"corrosion", "all"}  # no cracking in the cohort
    q = out["all"]
    assert q["spread_vs_photos"]["damages"] == len(d)
    assert 0 <= q["spread_vs_photos"]["records_only"]["latent_icc"]["estimate"] < 1
    assert q["site_mean_reliability"]["sites"] == 20


# --- 5. record consistency -------------------------------------------------------------------


def _mv(*numbers: float, unit: str = "mm") -> tuple[tuple[float, ...], str]:
    return tuple(numbers), unit


def test_repeat_stats_split_multi_numbers_and_grade_change() -> None:
    items = {
        "c1": [("s1", _mv(0.2), _mv(0.2), "b", "b"),
               ("s1", _mv(1.0, 2.0), _mv(1.0, 2.0), "b", "c"),
               ("s1", _mv(3.0, 4.0), _mv(3.0, 5.0), "c", "c")],
        "c2": [("s2", _mv(1.0, 2.0), _mv(1.0, 2.0), "c", "d"),
               ("s2", _mv(0.3), _mv(0.4), "c", "c"),
               ("s2", _mv(0.5), _mv(0.5), None, "c")],
    }  # fmt: skip
    out = fx.repeat_stats(items, n_boot=50)
    assert out["measured_keys"] == 6
    assert out["multi_number_repeat"]["share"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["multi_number_repeat"]["n"] == 3
    g = out["repeat_when_grade_changed"]
    assert g["changed"]["share"] == pytest.approx(1.0) and g["changed"]["n"] == 2
    assert g["unchanged"]["share"] == pytest.approx(1 / 3, abs=1e-4) and g["unchanged"]["n"] == 3
    assert g["difference_changed_minus_unchanged"]["estimate"] == pytest.approx(2 / 3)
    assert "keys_in_strata" in g["unchanged"]["vs_chance"]


def _write_form(folder: Path, rows: list[tuple[str, ...]], form: int = 11) -> None:
    spans: dict[str, list[dict[str, str]]] = defaultdict(list)
    for span, code, element, kind, grade, value, unit in rows:
        spans[span].append({"part_material_code": code, "element_no": element,
                            "damage_type_value": kind, "damage_level": grade,
                            "fixed_get_value": value, "fixed_get_unit": unit})  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    data = {"result": [{"nendo": "x", "spans": [{"diameter": s, "rows": r}
                                                for s, r in spans.items()]}]}  # fmt: skip
    (folder / f"{form}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


EARLIER_ROWS = [("1", "Mg", "0101", "腐食", "c", "10x20", "mm×mm"),
                ("1", "Mg", "0102", "ひびわれ", "b", "0.2", "mm"),
                ("1", "Mg", "0103", "腐食", "b", "", "")]  # fmt: skip


def test_registry_key_pairs_read_as_registry_score(tmp_path: Path) -> None:
    fid = "F 001"
    cache, pdf = tmp_path / "cache", tmp_path / "pdf_rows"
    quoted = urllib.parse.quote(fid, safe="")
    _write_form(cache / "report" / "2019" / quoted, EARLIER_ROWS)
    _write_form(cache / "report" / "2019" / quoted, [], form=12)
    _write_form(pdf / "report" / "2024" / quoted,
                [("1", "Mg", "0101", "腐食", "d", "10x20", "mm×mm"),
                 ("1", "Mg", "0102", "ひびわれ", "b", "0.3", "mm"),
                 ("1", "Mg", "0103", "腐食", "c", "5", "mm")])  # fmt: skip
    coverage, items = fx.registry_key_pairs(cache, fid, pdf)
    assert coverage == pytest.approx(1.0)
    state = later_state(cache, fid, 2024, pdf_root=pdf)
    assert [it[:3] for it in items] == state["measured_pairs"]
    assert [(it[3], it[4]) for it in items] == [("c", "d"), ("b", "b")]
    assert fx.registry_key_pairs(cache, "missing", pdf) is None


def test_printed_previous_grade_against_the_form(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _write_form(cache / "report" / "2019" / "F001", EARLIER_ROWS)

    def block(element: str, kind: str, previous_grade: str, **extra: Any) -> dict[str, Any]:
        return {"bridge": extra.pop("bridge", "F001"), "span": "1", "member_code": "Mg",
                "element_no": element, "damage_type": kind, "previous_grade": previous_grade,
                "previous_no": None, **extra}  # fmt: skip

    blocks = [block("0101", "腐食", "c"),
              block("0101", "腐食", "", previous_no="2", previous_year=2019),
              block("0102", "ひびわれ", "c"),  # the form says b
              block("0103", "腐食", "b"),
              block("0104", "腐食", "b"),  # not in the form
              block("0101", "腐食", "c", member_code=""),
              block("0101", "腐食", "b", bridge="F002")]  # fmt: skip
    out = fx.printed_vs_form(blocks, cache)
    assert out["counts"]["bridges_without_form"] == 1
    assert out["counts"]["keys_matched_exact"] == 3
    assert out["counts"]["keys_not_in_form"] == 1
    agreement = out["agreement"]
    assert agreement["all_keys|all"]["share"] == pytest.approx(2 / 3, abs=1e-4)
    assert agreement["all_keys|corrosion"]["share"] == pytest.approx(1.0)
    assert agreement["all_keys|cracking"]["share"] == pytest.approx(0.0)
    assert agreement["previous_photographs_2019|all"]["n"] == 1
    assert out["direction"] == {"same": 2, "printed_more_severe": 1}
    assert out["printed_vs_form"]["c>b"] == 1


def test_better_without_repair() -> None:
    rows = [_row("better", "u1"), _row("better", "u2"),
            _row("better", "u3", damage_type="ひびわれ"), _row("better", "u4", damage_type="ひびわれ"),
            _row("better", "u5", damage_type="ひびわれ"), _row("same", "u6")]  # fmt: skip
    texts = [fx.RecordText(memos=("補修済み。",), found=True),
             fx.RecordText(memos=("腐食が見られる。",), found=True),
             fx.RecordText(findings=("ひびわれ注入による補修跡が見られる。",), found=True),
             fx.RecordText(labels=(("repaired", "memo"),), found=True),
             fx.RecordText(), fx.RecordText()]  # fmt: skip
    out = fx.better_without_repair(rows, texts)
    assert out["corrosion"]["lacking_repair"]["share"] == pytest.approx(0.5)
    assert out["cracking"]["lacking_repair"]["share"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["all"]["better"] == 5
    assert out["all"]["lacking_repair"]["share"] == pytest.approx(0.4)
    assert out["all"]["lacking_repair_with_text"]["share"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["all"]["components"] == {"memo_repaired": 1, "repair_words": 2,
                                        "record_label_repaired": 1}  # fmt: skip


def _write_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def test_db_texts_join_memos_and_golds(tmp_path: Path) -> None:
    records = [{"photo": "p1", "bridge_id": "B1", "serial": 1, "damage_type": "腐食",
                "inspection_year": 2024},
               {"photo": "p1", "bridge_id": "B1", "serial": 2, "damage_type": "ひびわれ",
                "inspection_year": 2024},
               {"photo": "p9", "bridge_id": "B1", "serial": 3, "damage_type": "腐食",
                "inspection_year": 2024}]  # fmt: skip
    raws = [{"橋梁管理番号": "B1", "連番": 1, "メモ": "当て板で補修済み。"},
            {"橋梁管理番号": "B1", "連番": 2, "メモ": "ひびわれ幅0.2mm。"},
            {"橋梁管理番号": "B1", "連番": 3, "メモ": "関係ない"}]  # fmt: skip
    _write_gz(tmp_path / "records" / "01.jsonl.gz", records)
    _write_gz(tmp_path / "raw" / "01" / "tbl_photos.jsonl.gz", raws)
    _write_gz(tmp_path / "golds.jsonl.gz",
              [{"photo": "p1", "finding": "腐食が見られる。", "progression": "repaired",
                "progression_source": "degrees"}])  # fmt: skip
    memos = fx.memos_by_photo(tmp_path, {"p1"})
    assert [m for _, m, _ in memos["p1"]] == ["当て板で補修済み。", "ひびわれ幅0.2mm。"]
    cohort = fx.Cohort("kanto", fx.COHORTS["kanto"], tmp_path, {}, tmp_path, [])
    rows = [_row("better", "u1", current=[{"photo": "p1"}], inspection_year=2024)]
    (text,) = fx.db_texts(cohort, rows)
    assert text.memos == ("当て板で補修済み。",)  # the corrosion record's memo only
    assert text.findings == ("腐食が見られる。",)
    assert text.labels == (("repaired", "degrees"),)
    flags = fx.repair_flags(text)
    assert flags["memo_repaired"] and flags["repair_words"] and not flags["record_label_repaired"]


# --- the pairs_main guard and the command line -----------------------------------------------


def _chubu_tree(tmp_path: Path, with_main: bool = True) -> Path:
    root = tmp_path / "data" / "chubu_v1"
    (root / "pairs").mkdir(parents=True)
    if with_main:
        (root / "pairs_main").mkdir()
    config = tmp_path / "configs" / "audit_chubu.yaml"
    config.parent.mkdir()
    config.write_text("root: ../data/chubu_v1\nraters: {}\n", encoding="utf-8")
    return config


def test_guard_refuses_unfiltered_chubu(tmp_path: Path) -> None:
    _chubu_tree(tmp_path)
    pairs = tmp_path / "data" / "chubu_v1" / "pairs"
    with pytest.raises(ValueError, match="pairs_main") as error:
        refuse_unfiltered_chubu(pairs)
    assert str(error.value) == CHUBU_UNFILTERED
    refuse_unfiltered_chubu(pairs, allow=True)
    refuse_unfiltered_chubu(pairs.parent / "pairs_main")
    refuse_unfiltered_chubu(tmp_path / "data" / "v1" / "pairs")


def test_guard_needs_pairs_main_beside(tmp_path: Path) -> None:
    _chubu_tree(tmp_path, with_main=False)
    refuse_unfiltered_chubu(tmp_path / "data" / "chubu_v1" / "pairs")


def test_guarded_command_lines(tmp_path: Path) -> None:
    config = _chubu_tree(tmp_path)
    out = tmp_path / "out.json"
    calls = [
        (audit_strata.main, ["--config", str(config), "--half", "all", "--out", str(out)]),
        (spread_vs_photos.main, ["--config", str(config), "--half", "all", "--out", str(out)]),
        (visible_shares.main, ["--config", str(config), "--audit", str(tmp_path / "a.json"),
                               "--out", str(out)]),
    ]  # fmt: skip
    for main, args in calls:
        with pytest.raises(ValueError, match="pairs_main"):
            main(args)
        with pytest.raises(FileNotFoundError):  # past the guard: no cross.jsonl.gz here
            main([*args, "--allow-unfiltered-chubu"])
    pairs_main = str(tmp_path / "data" / "chubu_v1" / "pairs_main")
    with pytest.raises(FileNotFoundError):
        spread_vs_photos.main(["--config", str(config), "--pairs", pairs_main, "--half", "all",
                               "--out", str(out)])  # fmt: skip


def test_load_cohort_refuses_unfiltered_chubu(tmp_path: Path) -> None:
    config = _chubu_tree(tmp_path)
    paths = {"chubu_config": config, "chubu_pairs": tmp_path / "data" / "chubu_v1" / "pairs"}
    with pytest.raises(ValueError, match="pairs_main"):
        fx.load_cohort("chubu", paths)


def test_main_skips_what_is_missing(tmp_path: Path) -> None:
    out = tmp_path / "out" / "extras.json"
    fx.main(["--repo-root", str(tmp_path), "--out", str(out), "--n-boot", "5"])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["skipped_cohorts"]) == set(fx.COHORTS)
    assert report["reweighted_national"]["national_s1"]["skipped"].startswith("missing input")
    assert "skipped" in report["record_consistency"]["national_registry"]
    assert "skipped" in report["record_consistency"]["printed_prev_grade_vs_form"]
    assert report["record_consistency"]["better_without_repair"] == {}


def test_paths_and_json(tmp_path: Path) -> None:
    paths = fx.resolve_paths(tmp_path, ["xroad_cache=elsewhere/cache"])
    assert paths["xroad_cache"] == (tmp_path / "elsewhere" / "cache").resolve()
    assert paths["chubu_pairs"].parts[-2:] == ("chubu_v1", "pairs_main")
    with pytest.raises(SystemExit):
        fx.resolve_paths(tmp_path, ["nope=x"])
    assert fx._json({"a": np.float64("nan"), "b": [np.int64(2), (1.5, math.inf)]}) == {
        "a": None,
        "b": [2, [1.5, None]],
    }


def test_ipw_excludes_new_g0_a_and_cancels_within_strata() -> None:
    rows, delta = [], []
    # Two regions, two grades (b, d), plus anomalous g0='a' rows that must be excluded
    for area, p_w, p_s in [("R1", 0.5, 0.1), ("R2", 0.25, 0.5)]:
        for g0 in ("b", "d"):
            for k in range(10):
                rows.append(_row("worse", f"{area}-u{k % 4}", area, "腐食", g0))
                delta.append(0.6 if g0 == "b" else 0.2)
                rows.append(_row("same", f"{area}-u{k % 4}", area, "腐食", g0))
                delta.append(0.0)
        rows.append(_row("worse", f"{area}-u0", area, "腐食", "a"))
        delta.append(-10.0)  # would wreck AUROC if kept with weight 100
    shares = {
        "corrosion": {
            "R1|worse": {"paired_share": 0.05},  # diluted by g0='a'
            "R1|worse|by_previous_grade": {
                "a": {"damages": 200, "paired": 1, "paired_share": 0.005},
                "b": {"damages": 20, "paired": 10, "paired_share": 0.5},
                "d": {"damages": 20, "paired": 10, "paired_share": 0.5},
            },
            "R1|same": {"paired_share": 0.1},
            "R1|same|by_previous_grade": {
                "b": {"damages": 100, "paired": 10, "paired_share": 0.1},
                "d": {"damages": 50, "paired": 10, "paired_share": 0.2},
            },
            "R2|worse": {"paired_share": 0.05},
            "R2|worse|by_previous_grade": {
                "a": {"damages": 200, "paired": 1, "paired_share": 0.005},
                "b": {"damages": 40, "paired": 10, "paired_share": 0.25},
                "d": {"damages": 40, "paired": 10, "paired_share": 0.25},
            },
            "R2|same": {"paired_share": 0.5},
            "R2|same|by_previous_grade": {
                "b": {"damages": 20, "paired": 10, "paired_share": 0.5},
                "d": {"damages": 20, "paired": 10, "paired_share": 0.5},
            },
        }
    }
    out = fx.ipw_selection(fx.Damages.of(rows, delta), shares, n_boot=10)["corrosion"]
    assert out["excluded_new_g0_a"] == 2
    assert out["at_floor"] == 0
    # Under sample van Elteren combination, w_rc cancels identically within region,
    # and w_rcg cancels identically within (region, g0):
    assert out["within_region"]["ipw_region_change_minus_unweighted"]["estimate"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert out["within_region_grade"]["ipw_region_change_grade_minus_unweighted"][
        "estimate"
    ] == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(
        out["within_region_grade_population_pairs"]["ipw_region_change_grade"]["estimate"]
    )


def test_reweighted_regions_requires_min_controls_too() -> None:
    rows, delta = [], []
    # Region S has 20 positives (>=15) but only 5 controls (<15), so it must not enter eligible
    for k in range(20):
        rows.append(_row("worse", f"S{k % 4}", "S", "腐食"))
        delta.append(0.0)
    for k in range(5):
        rows.append(_row("same", f"S{k % 4}", "S", "腐食"))
        delta.append(0.0)
    for k in range(20):
        rows.append(_row("worse", f"L{k % 4}", "L", "腐食"))
        delta.append(1.0)
    for k in range(30):
        rows.append(_row("same", f"L{k % 4}", "L", "腐食"))
        delta.append(0.0)
    out = fx.reweighted_regions(fx.Damages.of(rows, delta), {"S": 1000, "L": 100}, [], n_boot=10)
    cor = out["corrosion_worsening"]
    assert cor["eligible_regions"] == ["L"]
    assert cor["min5_regions"] == ["L", "S"]
    assert cor["bridge_population_weighted"]["estimate"] == pytest.approx(1.0)
    assert cor["van_elteren_eligible"]["estimate"] == pytest.approx(1.0)


def test_corrosion_same_type_zero_keeps_every_parsed_pair() -> None:
    from cgm_ml.eval.audit import Rater

    # p_prev has ONLY coating deterioration answers -> dropped by same_type_only, kept (0.0) by same_type_zero
    coat = '{"finding": "x", "damage_type": "防食機能の劣化", "degree": "e", "secondary": []}'
    corr_d = '{"finding": "x", "damage_type": "腐食", "degree": "d", "secondary": []}'
    corr_b = '{"finding": "x", "damage_type": "腐食", "degree": "b", "secondary": []}'
    rater = Rater(
        greedy={"prev:p0": coat, "cur:p1": corr_d, "prev:c0": corr_b, "cur:c1": corr_b},
        samples={},
    )
    rows = [
        _row("worse", "u1", "R", "腐食", "b", "d", previous=[{"image_hash": "p0"}], current=[{"record_id": "p1"}]),
        _row("same", "u2", "R", "腐食", "b", "b", previous=[{"image_hash": "c0"}], current=[{"record_id": "c1"}]),
    ]
    res = fx.corrosion_no_attrition_and_transitions(rows, rater, national=False, n_boot=5)
    assert res["same_type_zero"]["pairs"] == 2 and res["same_type_zero"]["kept_share"] == 1.0
    assert res["same_type_only"]["pairs"] == 1 and res["same_type_only"]["kept_share"] == 0.5
    assert res["same_type_zero"]["worse"]["estimate"] == pytest.approx(1.0)
