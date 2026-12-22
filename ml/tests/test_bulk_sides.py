import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cgm_ml.eval import bulk_sides
from cgm_ml.eval.bulk_sides import classify, describe, excess, position


class _Rater:
    """Severity by photograph id, as ``audit.Rater.severity`` gives it."""

    def __init__(self, values: dict[str, float]) -> None:
        self.values = values

    def severity(self, photo_id: str, damage_type: str | None = None) -> float:
        return self.values.get(photo_id, float("nan"))


def _row(k: int, unit: str, g0: str, g1: str, change: str) -> dict[str, Any]:
    return {"unit": unit, "bridge": f"b-{unit}", "office": f"o-{unit}", "area": "四国",
            "damage_type": "腐食", "g0": g0, "g1": g1, "change": change,
            "previous": [{"image_hash": f"p{k}", "photo": f"p{k}.jpg"}],
            "current": [{"record_id": f"c{k}"}]}  # fmt: skip


def _cohort() -> tuple[list[dict[str, Any]], _Rater]:
    rows, values = [], {}

    def add(unit: str, g0: str, g1: str, change: str, prev: float, cur: float) -> None:
        k = len(rows)
        rows.append(_row(k, unit, g0, g1, change))
        values[f"prev:p{k}"], values[f"cur:c{k}"] = prev, cur

    for u in range(6):  # other units: photographs look like their grades
        for _ in range(4):
            add(f"o{u}", "b", "b", "same", 0.25, 0.25)
        for _ in range(4):
            add(f"o{u}", "d", "d", "same", 0.75, 0.75)
        add(f"o{u}", "b", "d", "worse", 0.25, 0.75)
    for u in range(2):  # bulk units: b -> d, but the previous photograph already looked like d
        for _ in range(6):
            add(f"bulk{u}", "b", "d", "worse", 0.75, 0.75)
    return rows, _Rater(values)


def test_excess_is_against_the_reference_cell_of_the_same_grade() -> None:
    rows, rater = _cohort()
    prev = np.array([rater.severity(f"prev:{r['previous'][0]['image_hash']}") for r in rows])
    reference = np.array([not r["unit"].startswith("bulk") for r in rows])
    e = excess(rows, prev, "g0", reference, "national")
    bulk = ~reference
    assert e[bulk] == pytest.approx(np.full(bulk.sum(), 0.5))
    assert e[reference] == pytest.approx(np.zeros(reference.sum()))


def test_excess_needs_min_cell_photographs_and_prefers_a_full_regional_cell() -> None:
    rows = [{"damage_type": "腐食", "g0": "b", "area": "北海道"} for _ in range(25)]
    rows += [{"damage_type": "腐食", "g0": "b", "area": "四国"} for _ in range(5)]
    rows += [{"damage_type": "ひびわれ", "g0": "c", "area": "四国"} for _ in range(5)]
    values = np.array([0.2] * 25 + [0.6] * 5 + [0.4] * 5)
    reference = np.ones(len(rows), dtype=bool)
    national = excess(rows, values, "g0", reference, "national")
    area = excess(rows, values, "g0", reference, "area")
    # the national corrosion-b cell (30 photographs, mean 0.2667); the cracking cell has only 5
    assert national[0] == pytest.approx(0.2 - (25 * 0.2 + 5 * 0.6) / 30)
    assert np.isnan(national[-1])
    # Hokkaido's own cell holds 25 photographs; Shikoku's 5 fall back to the nation's
    assert area[0] == pytest.approx(0.0)
    assert area[25] == pytest.approx(0.6 - (25 * 0.2 + 5 * 0.6) / 30)


def test_describe_finds_the_previous_photograph_out_of_line() -> None:
    rows, rater = _cohort()
    out = describe(rows, rater, n_boot=200)
    assert out["bulk_units"] == 2
    assert out["group_sizes"] == {"bulk_worse": 12, "other_worse": 6, "same": 48, "better": 0}
    assert out["bulk_worse_transitions"] == {"b->d": 12}
    q = out["national"]["all_types"]
    assert q["previous"]["bulk_minus_other_worse"]["estimate"] == pytest.approx(0.5)
    assert q["previous"]["bulk_minus_other_worse_office"]["estimate"] == pytest.approx(0.5)
    assert q["current"]["bulk_minus_other_worse"]["estimate"] == pytest.approx(0.0)
    assert math.isnan(q["previous"]["better"]["estimate"])
    # replicates drawing no bulk office have no value, and say so
    assert 0 < q["previous"]["bulk_worse_office"]["no_value_share"] < 0.5
    assert out["position"] == {"previous": "above", "current": "undecided"}
    assert out["transitions"]["bulk_worse"]["b->d"]["previous"] == pytest.approx(0.5)
    assert out["transitions"]["other_worse"]["b->d"]["current"] == pytest.approx(0.0)
    means = out["bulk_worse_office_means"]
    assert [m["damages"] for m in means] == [6, 6] and not means[0]["unit_fallback"]
    assert means[0]["previous"] == pytest.approx(0.5)
    assert set(out["rules"]) == {"4+ pairs, 75%+ worse", "6+ pairs, 90%+ worse"}
    assert out["reading_counts"] == {"units": 2, "known_offices": 2,
                                     "known_offices_with_5_damages": 2, "damages": 12}  # fmt: skip
    assert out["without_both_excesses"]["bulk_worse"]["damages"] == 0
    without = out["national"]["without_largest_bulk_office"]["previous"]
    assert without["bulk_worse"]["estimate"] == pytest.approx(0.5)  # the other bulk office


def _q(low: float, high: float) -> dict[str, float]:
    return {"estimate": (low + high) / 2, "low": low, "high": high}


def test_classify_needs_both_quantities_and_both_baselines() -> None:
    def result(prev_diff, prev_own, cur_diff, cur_own, area_prev_diff=None):
        def part(pd):
            return {"all_types": {
                "previous": {"bulk_minus_other_worse_office": pd, "bulk_worse_office": prev_own},
                "current": {"bulk_minus_other_worse_office": cur_diff, "bulk_worse_office": cur_own},
            }}  # fmt: skip

        return {"national": part(prev_diff), "area": part(area_prev_diff or prev_diff)}

    up, down, zero = _q(0.1, 0.3), _q(-0.3, -0.1), _q(-0.1, 0.1)
    assert classify(result(up, up, zero, zero), "previous") == "above"
    assert classify(result(up, up, zero, zero), "current") == "undecided"
    assert classify(result(up, up, down, down), "current") == "below"
    # the comparison alone (the bulk group's own mean contains 0) is not enough
    assert classify(result(up, zero, zero, zero), "previous") == "undecided"
    # the two baselines must agree
    assert classify(result(up, up, zero, zero, area_prev_diff=zero), "previous") == "undecided"
    nan = {"estimate": float("nan"), "low": float("nan"), "high": float("nan")}
    assert classify(result(nan, nan, zero, zero), "previous") == "undecided"
    assert position(up) == "above" and position(down) == "below" and position(zero) == "undecided"


def _gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _confirm_setup(tmp_path: Path, monkeypatch, preregistration: str = bulk_sides.ADDENDUM):
    rows, rater = _cohort()
    monkeypatch.setattr(bulk_sides, "REPO", tmp_path)
    monkeypatch.setattr(bulk_sides, "check_final",
                        lambda *a, **k: {"preregistration": preregistration})  # fmt: skip
    monkeypatch.setattr(bulk_sides, "load_rater", lambda spec, root: rater)
    config = tmp_path / "ml/configs/c.yaml"
    config.parent.mkdir(parents=True)
    config.write_text('root: ../../photos\nraters:\n  E7:\n    greedy: ["eval/a.jsonl"]\n'
                      '  E14:\n    greedy: ["eval/b.jsonl"]\n')  # fmt: skip
    photos = tmp_path / "photos"
    _gz(photos / "pairs/cross.jsonl.gz", rows)
    _gz(photos / "pairs/within.jsonl.gz", [{"x": 2}])
    (photos / "eval").mkdir()
    (photos / "eval/a.jsonl").write_text("{}\n")
    (photos / "eval/b.jsonl").write_text("{}\n")
    # every other previous photograph is small (600 px), the rest 900 px
    _gz(photos / "blocks.jsonl.gz", [{"image": f"p{k}.jpg", "width": 900 if k % 2 else 600,
                                      "height": 400} for k in range(len(rows))])  # fmt: skip
    record = {rel: hashlib.sha256((photos / rel).read_bytes()).hexdigest()
              for rel in ("eval/a.jsonl", "eval/b.jsonl", "pairs/cross.jsonl.gz",
                          "pairs/within.jsonl.gz", "blocks.jsonl.gz")}  # fmt: skip
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(record))
    h1 = {"estimate": 0.75, "p_above": 0.0, "supported": True}
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({
        "half": "all", "n_boot": 10, "pairs": str(photos / "pairs"),
        "config": "ml/configs/c.yaml",
        "answers_record_sha256": hashlib.sha256(answers.read_bytes()).hexdigest(),
        "raters": {"E7": {"decisions": {"H1": h1}}, "E14": {"decisions": {"H1": h1}}}}))  # fmt: skip
    out = tmp_path / "sides.json"
    argv = ["describe", "--config", str(config), "--pairs", str(photos / "pairs"), "--audit",
            str(audit), "--answers", str(answers), "--n-boot", "10", "--out", str(out)]  # fmt: skip
    return argv, photos, out


def test_describe_refuses_before_the_addendum_is_final(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bulk_sides, "FINAL_SIDES", tmp_path / "final.json")
    config = bulk_sides.REPO / "ml/configs/audit_confirm.yaml"
    with pytest.raises(SystemExit, match="not final"):
        bulk_sides.main(["describe", "--config", str(config), "--pairs", str(tmp_path),
                         "--audit", str(tmp_path / "a.json"), "--answers",
                         str(tmp_path / "b.json"), "--out", str(tmp_path / "o.json")])  # fmt: skip


def test_describe_refuses_a_final_record_of_another_document(tmp_path, monkeypatch) -> None:
    argv, *_ = _confirm_setup(tmp_path, monkeypatch, preregistration="docs/research/other.md")
    with pytest.raises(SystemExit, match="does not make"):
        bulk_sides.main(argv)


def test_describe_refuses_changed_pairs_and_another_audit(tmp_path, monkeypatch) -> None:
    argv, photos, out = _confirm_setup(tmp_path, monkeypatch)
    i = argv.index("--n-boot")
    with pytest.raises(SystemExit, match="not cgm_ml.eval.confirm_audit"):
        bulk_sides.main([*argv[: i + 1], "20", *argv[i + 2 :]])
    _gz(photos / "pairs/cross.jsonl.gz", [{"changed": True}])
    with pytest.raises(SystemExit, match="pairs/cross.jsonl.gz"):
        bulk_sides.main(argv)
    assert not out.exists()


def test_describe_runs_once_and_says_when_too_small_to_read(tmp_path, monkeypatch) -> None:
    argv, _, out = _confirm_setup(tmp_path, monkeypatch)
    bulk_sides.main(argv)
    report = json.loads(out.read_text(encoding="utf-8"))
    s7, s14 = report["raters"]["E7"]["summary"], report["raters"]["E14"]["summary"]
    assert s7["primary"] and s7["V-H1"]["supported"] is True
    assert s14["V-H1"]["supported"] is None
    assert s7["reading_counts"] == {"units": 2, "known_offices": 2,
                                    "known_offices_with_5_damages": 2, "damages": 12}  # fmt: skip
    assert s7["enough_to_read"] is False  # 2 units, 2 offices, 12 damages
    assert s7["read"] is False and s7["sentence"] is None
    assert s7["position"] == {"previous": "above", "current": "undecided"}
    assert s7["bulk_minus_other_worse_office"]["previous"]["estimate"] == pytest.approx(0.5)
    big = report["raters"]["E7"]["national"]["previous_800px_or_more"]["previous"]
    assert big["bulk_worse"]["estimate"] == pytest.approx(0.5)
    assert report["raters"]["E7"]["scope_sizes"]["previous_800px_or_more"]["bulk_worse"] == 6
    with pytest.raises(SystemExit, match="written once"):
        bulk_sides.main(argv)


def test_explore_writes_any_cohort(tmp_path, monkeypatch) -> None:
    argv, photos, _ = _confirm_setup(tmp_path, monkeypatch)
    out = tmp_path / "explore.json"
    bulk_sides.main(["explore", "--config", argv[2], "--n-boot", "10", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["raters"]["E7"]["bulk_units"] == 2


def test_explore_refuses_the_confirmation_cohort(tmp_path) -> None:
    config = tmp_path / "ml/configs/c.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("root: ../../data/xroad/photos/confirm2025\nraters: {}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="never reads the confirmation"):
        bulk_sides.main(["explore", "--config", str(config), "--out", str(tmp_path / "o.json")])


def test_the_sentence_is_written_when_enough_and_v_h1_holds() -> None:
    rows, rater = _cohort()
    result = describe(rows, rater, n_boot=50)
    result["reading_counts"] = {"units": 9, "known_offices_with_5_damages": 6, "damages": 217}
    audit = {"decisions": {"H1": {"estimate": 0.75, "p_above": 0.0, "supported": True}}}
    s = bulk_sides.summarize_sides(audit, result, primary=True, primary_supported=True)
    assert s["read"] and s["sentence"].startswith(
        "前回の写真は、同じ前回の程度と記録された写真より重く見え"
    )
    assert s["sentence"].endswith(
        "今回の写真は、同じ今回の程度と記録された写真と見分けられなかった。"
    )
    failed = {"decisions": {"H1": {"estimate": 0.52, "p_above": 0.3, "supported": False}}}
    no = bulk_sides.summarize_sides(failed, result, primary=True, primary_supported=False)
    assert no["sentence"] is None
    # E14's sentence follows E7's V-H1, whatever its own
    assert bulk_sides.summarize_sides(failed, result, primary=False, primary_supported=True)[
        "read"
    ]
    assert not bulk_sides.summarize_sides(audit, result, primary=False,
                                          primary_supported=False)["read"]  # fmt: skip


def test_describe_refuses_changed_blocks(tmp_path, monkeypatch) -> None:
    argv, photos, out = _confirm_setup(tmp_path, monkeypatch)
    _gz(photos / "blocks.jsonl.gz", [{"image": "p0.jpg", "width": 1, "height": 1}])
    with pytest.raises(SystemExit, match="blocks.jsonl.gz is not the file"):
        bulk_sides.main(argv)
    assert not out.exists()


def test_both_sides_are_averaged_over_the_same_damages() -> None:
    rows, rater = _cohort()
    k = len(rows)
    # three more bulk damages recorded a (no damage) before: no previous-side reference cell
    for j in range(3):
        rows.append(_row(k + j, "bulk0", "a", "d", "worse"))
        rater.values[f"prev:p{k + j}"], rater.values[f"cur:c{k + j}"] = 0.6, 0.95
    out = describe(rows, rater, n_boot=50)
    q = out["national"]["all_types"]
    # the current side leaves them out too (their current excess would be +0.20)
    assert q["current"]["bulk_worse"]["estimate"] == pytest.approx(0.0)
    assert out["national"]["damages_with_both"]["bulk_worse"] == 12
    left = out["without_both_excesses"]["bulk_worse"]
    assert left["damages"] == 3 and left["previous_visible_severity"] == pytest.approx(0.6)
    assert out["transitions"]["bulk_worse"]["a->d"] == {"damages": 3, "with_both": 0,
                                                       "previous": pytest.approx(float("nan"), nan_ok=True),
                                                       "current": pytest.approx(float("nan"), nan_ok=True)}  # fmt: skip
