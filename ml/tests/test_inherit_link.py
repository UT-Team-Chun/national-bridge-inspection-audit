"""S7 x S8: carry-over of measured values against recorded change on other keys, per site."""

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cgm_ml.eval.audit import half
from cgm_ml.eval.inherit_link import (
    carry_over,
    eligible_units,
    link,
    main,
    outcome_rows,
    read_keys,
    unit_offices,
)


def _state(grade: str, value: str | None, rows: int = 1, source: str = "row") -> dict[str, Any]:
    return {"grade": grade, "measured": value, "unit": "mm", "rows": rows, "source": source}


def _row(damage: str, unit: str, office: str, v0: str | None, v1: str | None,
         g0: str = "c", g1: str = "c", rows: int = 1, role: str = "fit", rows1: int = 1,
         source1: str = "row") -> dict[str, Any]:  # fmt: skip
    return {"damage": damage, "unit": unit, "office": office, "role": role, "key_coverage": 1.0,
            "damage_type": "腐食", "previous": _state(g0, v0, rows),
            "current": _state(g1, v1, rows1, source1)}  # fmt: skip


def _world(
    effect: float, seed: int = 0, role: str = "fit"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """40 units in 4 offices; a unit's carry-over share c (two-number values, grade unchanged),
    and its keys without an earlier value recording change at odds times exp(effect * 4 (c - 0.5))."""
    rng = np.random.default_rng(seed)
    rows, y, damage, p = [], [], [], []
    for u in range(40):
        c = (u % 10) / 10 + 0.05
        for j in range(40):
            v1 = "300x200" if rng.random() < c else f"{310 + j}x200"
            rows.append(_row(f"v{u}-{j}", f"u{u}", f"o{u % 4}", "300x200", v1, role=role))
        for j in range(300):
            d = f"k{u}-{j}"
            odds = 0.1 / 0.9 * np.exp(effect * (c - 0.5) * 4)
            event = int(rng.random() < odds / (1 + odds))
            rows.append(_row(d, f"u{u}", f"o{u % 4}", None, None, g1="d" if event else "c",
                             role=role))  # fmt: skip
            y.append(event)
            damage.append(d)
            p.append(0.1)
    pred = {"y": np.array(y), "damage": np.array(damage), "pred_table": np.array(p),
            "pred_physical_recal": np.array(p), "roles": np.array([role])}  # fmt: skip
    return rows, pred


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def test_keys_definitions_and_outcome_keys(tmp_path: Path) -> None:
    rows = [
        _row("a", "u1", "o1", "0.2", "0.2"),  # repeated, grade unchanged
        _row("b", "u1", "o1", "0.2", "0.3", g1="d"),  # changed with the grade
        _row("c", "u1", "o1", "300x200", "300x200"),  # repeated, two numbers
        _row("d", "u1", "o2", None, "0.2", g0="a"),  # a value only now: an outcome key (earlier)
        _row("e", "u1", "o1", None, None),  # no value: an outcome key either way
        _row("f", "u1", "o1", "0.2", "0.2", rows=2),  # folded before: out of both uses
        _row("g", "u1", "o1", None, None, rows1=2),  # folded now: still an outcome key
        _row("h", "u1", "o1", None, None, g1="a", source1="no_damage_row"),  # code 98 now: kept
    ]  # fmt: skip
    _write(tmp_path / "p.jsonl.gz", rows)
    keys = read_keys(tmp_path / "p.jsonl.gz", 0.8)
    assert carry_over(keys, "all_values") == {"u1": (2, 3)}  # f is left out
    assert carry_over(keys, "all_same_grade") == {"u1": (2, 2)}
    assert carry_over(keys, "multi_same_grade") == {"u1": (1, 1)}
    folded = read_keys(tmp_path / "p.jsonl.gz", 0.8, keep_folded=True)
    assert carry_over(folded, "all_values") == {"u1": (3, 4)}
    damage = ["a", "b", "c", "d", "e", "f", "g", "h", "zz"]
    assert outcome_rows(keys, damage, "earlier") == [3, 4, 6, 7]
    assert outcome_rows(keys, damage, "either") == [4, 6, 7]
    assert keys["h"]["y"] == {"new": None, "worse": 0} and keys["d"]["y"]["new"] == 1
    assert unit_offices(keys) == {"u1": "o1"}  # most keys
    assert read_keys(tmp_path / "p.jsonl.gz", 0.8, blind=True)["d"]["y"] is None


def test_link_finds_a_site_habit_and_not_a_null(tmp_path: Path) -> None:
    for effect in (-1.0, 0.0):
        rows, pred = _world(effect)
        _write(tmp_path / "p.jsonl.gz", rows)
        keys = read_keys(tmp_path / "p.jsonl.gz", 0.8)
        units, expected = eligible_units(keys, pred["damage"].tolist(), pred["pred_table"],
                                         "multi_same_grade")  # fmt: skip
        assert len(units) == 40 and min(expected.values()) == pytest.approx(30.0)  # noqa: PLR2004
        out = link(keys, pred, "multi_same_grade", n_boot=50, n_boot_or=30, n_perm=60)
        kl = out["key_level"]
        assert out["units_in_model"] == 40 and kl["converged"]  # noqa: PLR2004
        if effect < 0:
            assert kl["odds_ratio_per_0_1"] < 1 and kl["high"] < 1
            assert kl["p_permutation"] < 0.05 and out["unit_level"]["p_permutation"] < 0.05  # noqa: PLR2004
            assert out["spearman_within_office"]["estimate"] < 0
        else:
            assert kl["low"] < 1 < kl["high"]


def test_cli_counts_blind_then_links(tmp_path: Path) -> None:
    rows, pred = _world(-1.0, seed=2)
    _write(tmp_path / "p.jsonl.gz", rows)
    (tmp_path / "pred").mkdir()
    np.savez_compressed(tmp_path / "pred" / "worse_unit.npz", **pred)
    common = ["--predictions", str(tmp_path / "pred"), "--panel", str(tmp_path / "p.jsonl.gz"),
              "--out", str(tmp_path / "out"), "--n-boot", "20", "--n-boot-or", "10",
              "--n-perm", "20", "--definitions", "multi_same_grade"]  # fmt: skip
    main([*common, "--count-only"])
    count = json.loads((tmp_path / "out" / "count.json").read_text(encoding="utf-8"))
    assert count["outcomes"]["worse"]["multi_same_grade"] == {"eligible_units": 40}
    registered = count["provenance"]["worse_predictions_sha256"]
    main([*common, "--count-only", "--predictions-sha256", f"worse={registered}"])
    with pytest.raises(SystemExit):
        main([*common, "--count-only", "--predictions-sha256", "worse=" + "0" * 64])
    main([*common, "--drop-offices", "o1"])
    report = json.loads((tmp_path / "out" / "link_table.json").read_text(encoding="utf-8"))
    res = report["outcomes"]["worse"]["multi_same_grade"]
    assert res["sensitivity"]["without_offices"]["units"] == 30  # noqa: PLR2004
    assert report["provenance"]["worse_predictions_sha256"]
    (tmp_path / "blind").mkdir()
    np.savez_compressed(tmp_path / "blind" / "worse_unit.npz",
                        **{k: v for k, v in pred.items() if k != "y"})  # fmt: skip
    main([*common, "--blind-predictions", str(tmp_path / "blind"), "--name", "b.json"])
    altered = {k: v for k, v in pred.items() if k != "y"}
    altered["pred_table"] = altered["pred_table"] * 0.9
    np.savez_compressed(tmp_path / "blind" / "worse_unit.npz", **altered)
    with pytest.raises(SystemExit):
        main([*common, "--blind-predictions", str(tmp_path / "blind"), "--name", "b.json"])
    main([*common, "--expectation", "physical_recal", "--eligibility-expectation", "table"])
    report = json.loads(
        (tmp_path / "out" / "link_physical_recal.json").read_text(encoding="utf-8")
    )
    res = report["outcomes"]["worse"]["multi_same_grade"]
    assert res["eligibility"] == "table" and res["expectation"] == "physical_recal"


def test_confirm_keys_of_one_half_and_the_role_check(tmp_path: Path) -> None:
    rows, pred = _world(-1.0, seed=3, role="confirm")
    _write(tmp_path / "p.jsonl.gz", rows)
    (tmp_path / "SALT").write_text("s\n", encoding="utf-8")
    keys = read_keys(tmp_path / "p.jsonl.gz", 0.8, "confirm", lambda u: half(u, "s") == "B")
    in_b = {f"u{u}" for u in range(40) if half(f"u{u}", "s") == "B"}
    assert {k["unit"] for k in keys.values()} == in_b
    (tmp_path / "pred").mkdir()
    np.savez_compressed(tmp_path / "pred" / "worse_unit.npz", **pred)
    args = ["--predictions", str(tmp_path / "pred"), "--panel", str(tmp_path / "p.jsonl.gz"),
            "--out", str(tmp_path / "out"), "--n-boot", "20", "--n-boot-or", "10", "--n-perm", "20",
            "--definitions", "multi_same_grade", "--salt", str(tmp_path / "SALT")]  # fmt: skip
    main([*args, "--confirmatory", "--half", "B"])
    report = json.loads((tmp_path / "out" / "link_table.json").read_text(encoding="utf-8"))
    assert report["role"] == "confirm" and report["half"] == "B"
    with pytest.raises(SystemExit):  # fit keys against confirm predictions
        main(args)
    with pytest.raises(SystemExit):
        main([*args, "--half", "B"])
