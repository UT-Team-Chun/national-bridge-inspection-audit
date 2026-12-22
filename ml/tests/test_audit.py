"""The audit of recorded change with one consistent rater: severities, floor, offset, sample."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.audit import (
    Rater,
    answer_severity,
    audit,
    decide,
    expert_sample,
    half,
    main,
    region_repairs,
    visible_severity,
)


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": damage_type,
                       "degree": degree, "secondary": []}, ensure_ascii=False)  # fmt: skip


GRADES = ("a", "b", "c", "d", "e")


def test_answer_severity() -> None:
    assert answer_severity(_answer("腐食", "e")) == 1.0
    assert answer_severity(_answer("腐食", "a")) == 0.0
    assert answer_severity(_answer("損傷なし", "a")) == 0.0
    assert answer_severity("not json") is None
    assert visible_severity([_answer("腐食", "c"), _answer("腐食", "e"), "x"]) == 0.75
    # the recorded damage as the answer sees it: its family counts, another family is 0
    assert answer_severity(_answer("腐食", "d"), "防食機能の劣化") == 0.75
    assert answer_severity(_answer("亀裂", "e"), "腐食") == 0.0


def _world(seed: int = 0) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Rater]:
    rng = np.random.default_rng(seed)
    greedy: dict[str, str] = {}
    samples: dict[str, list[str]] = {}

    def photo(pid: str, level: float) -> None:  # level on 0..4, answered with noise
        answers = [GRADES[int(np.clip(round(level + rng.normal(0, 0.4)), 0, 4))] for _ in range(9)]
        greedy[pid] = _answer("腐食", answers[0])
        samples[pid] = [_answer("腐食", g) for g in answers[1:]]

    cross, within = [], []
    for i in range(600):
        unit = f"u{i % 60}"
        g0 = 2  # c
        worse = i % 10 == 0
        g1 = 3 if worse else 2
        photo(f"prev:p{i}", g0)
        photo(f"cur:c{i}", g1)
        cross.append({"damage": f"d{i}", "unit": unit, "office": "01", "damage_type": "腐食", "g0": GRADES[g0],
                      "g1": GRADES[g1], "change": "worse" if worse else "same",
                      "previous": [{"image_hash": f"p{i}"}],
                      "current": [{"record_id": f"c{i}"}]})  # fmt: skip
        photo(f"cur:w{i}a", 2)
        photo(f"cur:w{i}b", 2)
        within.append({"unit": unit, "damage_type": "腐食",
                       "current": [{"record_id": f"w{i}a"}, {"record_id": f"w{i}b"}]})  # fmt: skip
    return cross, within, Rater(greedy, samples)


def test_audit_sees_recorded_change_and_little_else() -> None:
    cross, within, rater = _world()
    report = audit(cross, within, rater, n_boot=100)
    overall = report["overall"]
    assert overall["damages"] == 600 and report["within_pairs"] == 600
    assert overall["worsening_auroc"]["estimate"] > 0.95  # recorded worse shows on the photos
    assert overall["worsening_shift"]["estimate"] > 0.15
    assert overall["direction_worse"]["estimate"] > 0.8
    assert abs(overall["direction_same"]["estimate"]) < 0.1  # unchanged look unchanged
    assert abs(report["cycle_offset"]["estimate"]) < 0.05  # one camera in both cycles here
    assert "腐食" in report["by_type"]
    assert report["without_largest_site"]["damages"] < 600


def test_expert_sample_draws_per_cell_and_records_sizes() -> None:
    cross, within, rater = _world()
    threshold = audit(cross, within, rater, n_boot=20)["threshold"]
    sample = expert_sample(cross, rater, threshold, per_cell=5, salt="s")
    assert sum(c["size"] for c in sample["cells"].values()) == 600
    assert all(c["sampled"] == min(5, c["size"]) for c in sample["cells"].values())
    assert len({d["damage"] for d in sample["damages"]}) == len(sample["damages"])


def test_halves_split_units_reproducibly() -> None:
    halves = [half(f"u{i}", "salt") for i in range(200)]
    assert set(halves) == {"A", "B"} and 60 < halves.count("A") < 140
    assert halves == [half(f"u{i}", "salt") for i in range(200)]


def test_main_reads_another_pairs_folder_with_every_unit(tmp_path: Path) -> None:
    """The national S1: pairs built elsewhere (xroad_pairs), every unit used, no halves."""
    cross, within, rater = _world()
    root, pairs = tmp_path / "root", tmp_path / "national/pairs"
    root.mkdir()
    (root / "SALT").write_text("salt")
    for name, rows in (("cross", cross), ("within", within)):
        write_jsonl_gz(pairs / f"{name}.jsonl.gz", [{**r, "role": "confirm"} for r in rows])
    with (root / "greedy.jsonl").open("w") as f:
        f.writelines(
            json.dumps({"id": k, "completions": [v]}) + "\n" for k, v in rater.greedy.items()
        )
    with (root / "samples.jsonl").open("w") as f:
        f.writelines(
            json.dumps({"id": k, "completions": v}) + "\n" for k, v in rater.samples.items()
        )
    config = tmp_path / "audit.yaml"
    config.write_text(yaml.safe_dump({"root": "root", "raters": {"E7": {
        "greedy": ["greedy.jsonl"], "samples": ["samples.jsonl"]}}}))  # fmt: skip
    out = tmp_path / "out"
    main(["--config", str(config), "--out", str(out), "--n-boot", "50",
          "--pairs", str(pairs), "--all-units"])  # fmt: skip
    report = json.loads((out / "audit.json").read_text())
    assert report["half"] == "all"
    assert report["raters"]["E7"]["overall"]["damages"] == 600  # noqa: PLR2004


def _regions(seed: int = 1) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Rater]:
    """Three regions: repairs show in 東北, not in 近畿; 沖縄 has too few repairs to test."""
    rng = np.random.default_rng(seed)
    greedy: dict[str, str] = {}

    def photo(pid: str, level: float) -> None:
        greedy[pid] = _answer(
            "腐食", GRADES[int(np.clip(round(level + rng.normal(0, 0.3)), 0, 4))]
        )

    cross, within = [], []
    plan = [("東北", 400, 60, True), ("近畿", 400, 60, False), ("沖縄", 100, 10, True)]
    for area, n, better, visible in plan:
        for i in range(n):
            pid = f"{area}{i}"
            change = "better" if i < better else ("worse" if i % 10 == 9 else "same")
            g0, g1 = (3, 1) if change == "better" else ((2, 3) if change == "worse" else (2, 2))
            photo(f"prev:{pid}", g0)
            photo(f"cur:{pid}", g1 if (visible or change != "better") else g0)
            cross.append({"damage": pid, "unit": f"{area}-u{i % 20:02d}", "office": f"{area}-o{i % 4}",
                          "area": area, "damage_type": "腐食", "g0": GRADES[g0], "g1": GRADES[g1],
                          "change": change, "previous": [{"image_hash": pid}],
                          "current": [{"record_id": pid}]})  # fmt: skip
        photo(f"cur:{area}wa", 2)
        photo(f"cur:{area}wb", 2)
        within.append({"unit": f"{area}-u00", "damage_type": "腐食",
                       "current": [{"record_id": f"{area}wa"}, {"record_id": f"{area}wb"}]})  # fmt: skip
    return cross, within, Rater(greedy, {})


def test_regions_office_clusters_and_decisions() -> None:
    cross, within, rater = _regions()
    report = audit(cross, within, rater, n_boot=200)
    regions = report["regions_repairs"]["regions"]
    assert regions["東北"]["passes"] and regions["東北"]["eligible"]
    assert regions["近畿"]["eligible"] and not regions["近畿"]["passes"]
    assert not regions["沖縄"]["eligible"]  # 10 damages recorded better: not tested
    assert report["regions_repairs"]["eligible"] == 2  # noqa: PLR2004
    assert not report["regions_repairs"]["supported"]  # every tested region must pass
    assert set(report["office_clusters"]) == {"overall", "by_type", "without_largest_site"}
    d = report["decisions"]
    assert d["H1"]["supported"] and d["interpreted"]
    assert not d["H2"]["tested"]  # no concrete cracking here
    assert d["H4"]["tested"] and d["H4"]["supported"]
    assert d["H3"]["tested"] and "p_holm" in d["H3"]


def test_the_largest_site_ties_go_to_the_smallest_id() -> None:
    cross, within, rater = _regions()
    report = audit(cross, within, rater, n_boot=20)
    per_site: dict[str, int] = {}
    for r in cross:
        if r["change"] == "worse":
            per_site[r["unit"]] = per_site.get(r["unit"], 0) + 1
    top = max(per_site.values())
    assert report["without_largest_site"]["site_worse"] == top
    left = {r["unit"] for r in cross} - {min(u for u, n in per_site.items() if n == top)}
    assert report["without_largest_site"]["damages"] == sum(1 for r in cross if r["unit"] in left)


def test_region_rule_needs_estimate_and_lower_bound() -> None:
    q = {"counts": {"better": 40}, "repair_auroc": {"estimate": 0.72, "low": 0.49, "high": 0.9}}
    assert not region_repairs({"x": q})["regions"]["x"]["passes"]  # lower bound at 0.49
    assert decide({"overall": {"repair_auroc": {"estimate": 0.6, "p_above": 0.2}},
                   "by_type": {}})["interpreted"] is False  # fmt: skip
