import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cgm_ml.eval import bulk_contrast
from cgm_ml.eval.bulk_contrast import (
    bulk_auroc,
    bulk_units,
    office_test,
    placements,
    strata_with_both,
    summarize_bulk,
)


def _pairs(unit: str, n: int, worse: int, damage_type: str = "腐食") -> list[dict[str, object]]:
    return [{"unit": unit, "damage_type": damage_type,
             "change": "worse" if k < worse else "same"} for k in range(n)]  # fmt: skip


def test_bulk_units_needs_enough_pairs_and_share() -> None:
    cross = _pairs("a", 5, 4) + _pairs("b", 4, 4) + _pairs("c", 10, 7) + _pairs("d", 6, 6)
    assert bulk_units(cross) == {"a", "d"}
    assert bulk_units(cross, min_pairs=4, share=1.0) == {"b", "d"}


def test_bulk_units_of_one_type_counts_only_that_type() -> None:
    cross = _pairs("a", 5, 5) + _pairs("a", 5, 0, "ひびわれ") + _pairs("b", 3, 3)
    assert bulk_units(cross) == set()  # 5 of 10 worse
    assert bulk_units(cross, damage_type="腐食") == {"a"}


def _arrays(rows: list[tuple[str, str, bool, float]]):
    change = np.array([c for c, _, _, _ in rows])
    stratum = np.array([s for _, s, _, _ in rows])
    in_bulk = np.array([b for _, _, b, _ in rows])
    delta = np.array([d for _, _, _, d in rows], dtype=float)
    return change, delta, in_bulk, stratum


def test_bulk_auroc_is_one_when_rest_shows_more_change() -> None:
    rows = [("worse", "s", False, 0.5), ("worse", "s", False, 0.4),
            ("worse", "s", True, -0.2), ("worse", "s", True, 0.0),
            ("same", "s", True, 9.0)]  # fmt: skip
    change, delta, in_bulk, stratum = _arrays(rows)
    f = bulk_auroc(change, delta, in_bulk, stratum)
    assert f(np.arange(len(rows))) == pytest.approx(1.0)


def test_bulk_auroc_weights_strata_by_van_elteren() -> None:
    # stratum a: 1 rest, 1 bulk, rest higher -> 1.0, weight 1*1/3
    # stratum b: 2 rest, 2 bulk, rest lower -> 0.0, weight 2*2/5
    rows = [("worse", "a", False, 1.0), ("worse", "a", True, 0.0),
            ("worse", "b", False, 0.0), ("worse", "b", False, 0.1),
            ("worse", "b", True, 0.5), ("worse", "b", True, 0.6),
            ("worse", "c", False, 0.3)]  # fmt: skip
    change, delta, in_bulk, stratum = _arrays(rows)
    f = bulk_auroc(change, delta, in_bulk, stratum)
    w_a, w_b = 1 / 3, 4 / 5
    assert f(np.arange(len(rows))) == pytest.approx(w_a / (w_a + w_b))


def test_bulk_auroc_is_nan_without_a_stratum_holding_both() -> None:
    rows = [("worse", "a", False, 1.0), ("worse", "b", True, 0.0), ("same", "a", True, 0.0)]
    change, delta, in_bulk, stratum = _arrays(rows)
    assert math.isnan(bulk_auroc(change, delta, in_bulk, stratum)(np.arange(len(rows))))


def test_strata_with_both_needs_bulk_and_other_worsening() -> None:
    rows = [("worse", "a", False, 0.0), ("worse", "a", True, 0.0),
            ("worse", "b", False, 0.0), ("same", "b", True, 0.0),
            ("worse", "c", True, 0.0)]  # fmt: skip
    change, _, in_bulk, stratum = _arrays(rows)
    assert strata_with_both(change, in_bulk, stratum) == ["a"]


def test_placements_count_larger_changes_and_half_the_ties() -> None:
    rows = [("worse", "a", False, 0.1), ("worse", "a", False, 0.3), ("worse", "a", False, 0.5),
            ("worse", "a", True, 0.3), ("worse", "a", True, 0.0),
            ("worse", "b", True, 0.0), ("same", "a", True, -1.0)]  # fmt: skip
    change, delta, in_bulk, stratum = _arrays(rows)
    place = placements(change, delta, in_bulk, stratum)
    assert place == {3: pytest.approx(0.5), 4: pytest.approx(1.0)}  # b has no other worsening


def test_office_test_averages_per_office_and_tests_against_one_half() -> None:
    place = {0: 0.9, 1: 0.7, 2: 0.6, 3: 0.8, 4: 0.75}
    offices = ["o1", "o1", "o2", "o3", "o3"]
    units = ["u1", "u2", "u3", "u4", "u4"]
    out = office_test(place, offices, units)
    assert (out["damages"], out["units"], out["offices"]) == (5, 4, 3)
    assert out["mean_of_office_means"] == pytest.approx((0.8 + 0.6 + 0.775) / 3)
    assert 0 < out["p"] < 0.05


def _result(units: int, offices: int, damages: int, p: float) -> dict[str, object]:
    return {"office_test": {"units": units, "offices": offices, "known_offices": offices,
                            "known_offices_with_5_damages": offices,
                            "unit_fallbacks": 0, "above_half": offices, "office_means": [],
                            "damages": damages, "p": p, "t": 2.0, "zero_spread": False,
                            "mean_of_office_means": 0.6},
            "bulk_auroc": {"estimate": 0.6}}  # fmt: skip


def test_summarize_bulk_reads_the_office_test_only_with_enough_counts() -> None:
    yes = {"decisions": {"H1": {"estimate": 0.7, "p_above": 0.001, "supported": True}}}

    def summary(result, primary=True):
        return summarize_bulk(yes, result, primary=primary)

    assert summary(_result(5, 3, 30, 0.01))["office_test"]["enough_to_read"] is True
    assert summary(_result(4, 3, 30, 0.01))["office_test"]["enough_to_read"] is False
    assert summary(_result(5, 2, 30, 0.01))["office_test"]["enough_to_read"] is False
    assert summary(_result(5, 3, 29, 0.01))["office_test"]["enough_to_read"] is False
    assert summary(_result(9, 9, 99, float("nan")))["office_test"]["p"] == 1.0
    assert summary(_result(9, 9, 99, 0.01), primary=False)["V-H1"]["supported"] is None
    assert "supported" not in summary(_result(9, 9, 99, 0.01))["office_test"]


def _unit(region: str, u: int, specs, office, size):
    rows = []
    for k, (damage_type, change, g0, g1) in enumerate(specs):
        rows.append({"unit": f"{region}-u{u}", "bridge": f"{region}-u{u}", "area": region,
                     "office": office, "damage_type": damage_type, "change": change,
                     "g0": g0, "g1": g1, "previous": [{"photo": f"p/{region}/{u}/{k}.jpg"}],
                     "_size": size})  # fmt: skip
    return rows


def _made_up_cohort() -> tuple[list[dict[str, object]], np.ndarray]:
    """Per region: u0 bulk under both rules (5 corrosion worse b->d, 1 cracking same); u1 bulk,
    no office (5 cracking worse d->e, 1 corrosion worse b->d); u2 bulk with 640 px previous
    photographs (6 worse b->d); u3 bulk under the corrosion-pair rule only (5 corrosion worse, 3
    cracking same); u4-u8 other units of 6 pairs (2 worse), u4 at 640 px, u5 without a size, u6 and
    u7 in one office, u8 without an office; u9-u11 other units of 3 pairs (1 worse)."""
    rng = np.random.default_rng(0)
    corr, crack = "腐食", "ひびわれ"
    cross: list[dict[str, object]] = []
    for region in ("北海道", "九州"):
        o = f"{region}-o"
        cross += _unit(
            region, 0, [(corr, "worse", "b", "d")] * 5 + [(crack, "same", "b", "b")], o + "0", 1000
        )
        cross += _unit(
            region, 1, [(crack, "worse", "d", "e")] * 5 + [(corr, "worse", "b", "d")], None, 1000
        )
        cross += _unit(
            region,
            2,
            [(corr if k % 2 else crack, "worse", "b", "d") for k in range(6)],
            o + "2",
            640,
        )
        cross += _unit(
            region,
            3,
            [(corr, "worse", "b", "d")] * 5 + [(crack, "same", "b", "b")] * 3,
            o + "3",
            1000,
        )
        for u in range(4, 9):
            specs = [(corr, "worse", "b", "d"), (crack, "worse", "b", "d")]
            specs += [(corr if k % 2 else crack, "same", "b", "b") for k in range(4)]
            office = None if u == 8 else (o + "67" if u in (6, 7) else f"{o}{u}")
            cross += _unit(region, u, specs, office, {4: 640, 5: None}.get(u, 1000))
        for u in range(9, 12):
            specs = [
                (corr, "worse", "b", "d"),
                (corr, "same", "b", "b"),
                (crack, "same", "b", "b"),
            ]
            cross += _unit(region, u, specs, f"{o}{u}", 1000)
    bulk = {f"{r}-u{u}" for r in ("北海道", "九州") for u in range(3)}
    delta = np.array([(-0.2 if r["unit"] in bulk else 0.3) if r["change"] == "worse" else 0.0
                      for r in cross]) + rng.normal(0, 0.05, len(cross))  # fmt: skip
    return cross, delta


def test_contrast_bulk_subsets_and_rules_leave_out_what_they_say(monkeypatch) -> None:
    cross, delta = _made_up_cohort()

    def fake(rows, _rater):
        return list(rows), np.array([r["change"] for r in rows]), delta

    monkeypatch.setattr(bulk_contrast, "visible_changes", fake)
    sizes = {str(r["previous"][0]["photo"]): r["_size"] for r in cross if r["_size"]}
    out = bulk_contrast.contrast_bulk(cross, rater=None, n_boot=30, sizes=sizes)
    q = out["office_test"]
    assert out["bulk_units_in_cohort"] == 6
    assert (q["units"], q["damages"], q["known_offices"], q["unit_fallbacks"]) == (6, 34, 4, 2)
    assert q["known_offices_with_5_damages"] == 4
    assert q["above_half"] == 6 and len(q["office_means"]) == 6
    assert out["bulk_auroc"]["estimate"] > 0.9
    assert out["corrosion_only"]["office_test"]["damages"] == 18
    assert out["worse_b_to_d_only"]["office_test"]["damages"] == 24
    small = out["previous_800px_or_more"]
    assert small["damages_without_size"] == 12
    assert small["office_test"]["damages"] == 22
    assert out["worse_elsewhere"] == 36
    assert out["other_units_with_5_pairs_only"]["worse_elsewhere"] == 30
    assert out["rules"]["4+ pairs, 75%+ worse"]["bulk_units_with_readable_damages"] == 6
    assert out["rules"]["6+ pairs, 90%+ worse"]["bulk_units_with_readable_damages"] == 4
    v_h3 = out["v_h3_without_bulk_units"]
    assert (
        v_h3["all_types_rule"]["units_left_out"],
        v_h3["corrosion_pairs_rule"]["units_left_out"],
    ) == (6, 4)
    for rule in ("all_types_rule", "corrosion_pairs_rule"):
        assert math.isfinite(v_h3[rule]["estimate"]), rule
    assert math.isfinite(out["bulk_worse_vs_same"]["estimate"])


def test_office_test_edge_cases() -> None:
    one = office_test({0: 0.9, 1: 0.8}, ["o1", "o1"], ["u1", "u2"])
    assert one["offices"] == 1 and math.isnan(one["p"])
    flat = office_test({0: 1.0, 1: 1.0, 2: 1.0}, ["o1", "o2", "o3"], ["u1", "u2", "u3"])
    assert flat["zero_spread"] and flat["p"] == 0.0
    flat_low = office_test({0: 0.2, 1: 0.2}, ["o1", "o2"], ["u1", "u2"])
    assert flat_low["zero_spread"] and flat_low["p"] == 1.0
    none = office_test({}, [], [])
    assert none["offices"] == 0 and math.isnan(none["mean_of_office_means"])
    fallback = office_test({0: 0.7, 1: 0.6}, ["o1", "unit:u2"], ["u1", "u2"])
    assert (fallback["known_offices"], fallback["unit_fallbacks"]) == (1, 1)
    small = office_test({k: 0.7 for k in range(7)}, ["o1"] * 5 + ["o2", "o3"], ["u"] * 7)
    assert (small["known_offices"], small["known_offices_with_5_damages"]) == (3, 1)


def test_previous_sizes_reads_the_long_side_of_each_block(tmp_path) -> None:
    _gz(tmp_path / "blocks.jsonl.gz", [{"image": "a.jpg", "width": 640, "height": 480},
                                       {"image": "b.jpg", "width": 900, "height": 1200},
                                       {"image": None, "width": 1, "height": 1},
                                       {"image": "c.jpg"}])  # fmt: skip
    assert bulk_contrast.previous_sizes(tmp_path / "blocks.jsonl.gz") == {
        "a.jpg": 640,
        "b.jpg": 1200,
    }


def test_difference_bootstrap_reports_the_difference_and_its_p() -> None:
    units, regions = [f"u{k}" for k in range(10)], ["r"] * 10
    up = bulk_contrast._difference_bootstrap(units, regions, lambda i: 0.8, lambda i: 0.5, 20)
    assert up["estimate"] == pytest.approx(0.3) and up["p_above"] == 0.0
    flat = bulk_contrast._difference_bootstrap(units, regions, lambda i: 0.5, lambda i: 0.5, 20)
    assert flat["estimate"] == pytest.approx(0.0) and flat["p_above"] == 1.0


def _gz(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def _setup(tmp_path: Path, monkeypatch, preregistration: str = bulk_contrast.ADDENDUM):
    monkeypatch.setattr(bulk_contrast, "REPO", tmp_path)
    monkeypatch.setattr(bulk_contrast, "check_final",
                        lambda *a, **k: {"preregistration": preregistration})  # fmt: skip
    config = tmp_path / "ml/configs/c.yaml"
    config.parent.mkdir(parents=True)
    config.write_text('root: ../../photos\nraters:\n  E7:\n    greedy: ["eval/a.jsonl"]\n')
    photos = tmp_path / "photos"
    _gz(photos / "pairs/cross.jsonl.gz", [{"x": 1}])
    _gz(photos / "pairs/within.jsonl.gz", [{"x": 2}])
    (photos / "eval").mkdir()
    (photos / "eval/a.jsonl").write_text("{}\n")
    _gz(photos / "blocks.jsonl.gz", [{"image": "a.jpg", "width": 1, "height": 1}])
    record = {rel: hashlib.sha256((photos / rel).read_bytes()).hexdigest()
              for rel in ("eval/a.jsonl", "pairs/cross.jsonl.gz", "pairs/within.jsonl.gz",
                          "blocks.jsonl.gz")}  # fmt: skip
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(record))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"half": "all", "n_boot": 10, "pairs": str(photos / "pairs"),
                                 "config": "ml/configs/c.yaml",
                                 "answers_record_sha256": hashlib.sha256(answers.read_bytes()).hexdigest()}))  # fmt: skip
    argv = ["describe", "--config", str(config), "--pairs", str(photos / "pairs"), "--audit",
            str(audit), "--answers", str(answers), "--n-boot", "10",
            "--out", str(tmp_path / "out.json")]  # fmt: skip
    return argv, photos, answers, audit


def test_the_describe_step_refuses_before_the_addendum_is_final(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bulk_contrast, "FINAL_BULK", tmp_path / "final.json")
    config = bulk_contrast.REPO / "ml/configs/audit_confirm.yaml"
    with pytest.raises(SystemExit, match="not final"):
        bulk_contrast.main(["describe", "--config", str(config), "--pairs", str(tmp_path),
                            "--audit", str(tmp_path / "a.json"), "--answers",
                            str(tmp_path / "b.json"), "--out", str(tmp_path / "o.json")])  # fmt: skip


def test_the_describe_step_refuses_a_final_record_of_another_document(
    tmp_path, monkeypatch
) -> None:
    argv, *_ = _setup(tmp_path, monkeypatch, preregistration="docs/research/other.md")
    with pytest.raises(SystemExit, match="does not make"):
        bulk_contrast.main(argv)


def test_the_describe_step_refuses_an_existing_output(tmp_path, monkeypatch) -> None:
    argv, *_ = _setup(tmp_path, monkeypatch)
    (tmp_path / "out.json").write_text("{}")
    with pytest.raises(SystemExit, match="run once"):
        bulk_contrast.main(argv)


def test_the_describe_step_refuses_other_pairs(tmp_path, monkeypatch) -> None:
    argv, *_ = _setup(tmp_path, monkeypatch)
    argv[argv.index("--pairs") + 1] = str(tmp_path)
    with pytest.raises(SystemExit, match="pairs must be"):
        bulk_contrast.main(argv)


def test_the_describe_step_refuses_answers_without_the_committed_sha256(
    tmp_path, monkeypatch
) -> None:
    argv, photos, *_ = _setup(tmp_path, monkeypatch)
    (photos / "eval/a.jsonl").write_text('{"changed": true}\n')
    with pytest.raises(SystemExit, match="not the answer file"):
        bulk_contrast.main(argv)


def test_the_describe_step_refuses_an_audit_it_did_not_come_from(tmp_path, monkeypatch) -> None:
    argv, _, _, audit = _setup(tmp_path, monkeypatch)
    record = json.loads(audit.read_text())
    audit.write_text(json.dumps({**record, "half": "A"}))
    with pytest.raises(SystemExit, match="confirm_audit"):
        bulk_contrast.main(argv)


def test_the_describe_step_refuses_blocks_without_the_committed_sha256(
    tmp_path, monkeypatch
) -> None:
    argv, photos, *_ = _setup(tmp_path, monkeypatch)
    _gz(photos / "blocks.jsonl.gz", [{"image": "other.jpg", "width": 2, "height": 2}])
    with pytest.raises(SystemExit, match="blocks"):
        bulk_contrast.main(argv)
