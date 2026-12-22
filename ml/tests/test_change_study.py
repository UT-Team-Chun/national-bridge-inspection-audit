"""The expert check of visible change: items, controls, photograph order, balanced raters, the
key's 2026-12-07 fields and the Chubu stratum."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest
from openpyxl import load_workbook
from PIL import Image

from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz, write_jsonl_gz
from cgm_ml.eval.audit import Rater, expert_sample, half
from cgm_ml.expert.change_study import (
    ATTENTION_PER_FILE,
    CHUBU_CONTROLS,
    CHUBU_PER_CELL,
    CHUBU_THRESHOLD,
    KANTO,
    PER_FILE,
    RATERS_PER_ITEM,
    answer_types,
    assign,
    cohort_items,
    context,
    draw_chubu_sample,
    lay_out,
    number_items,
    plan_items,
    read_chubu_pairs,
    read_rater,
    stratum_type_sizes,
)
from cgm_ml.expert.change_study import main as change_study_main


def _cross(i: int) -> dict:
    return {"damage": f"d{i}", "damage_type": "腐食", "member_class": "主桁・主構", "material": "鋼",
            "previous": [{"image_hash": f"p{i}"}], "current": [{"record_id": f"c{i}"}]}  # fmt: skip


def _within(i: int) -> dict:
    return {"damage": f"w{i}", "damage_type": "ひびわれ", "member_class": "床版",
            "material": "コンクリート",
            "current": [{"record_id": f"w{i}a"}, {"record_id": f"w{i}b"}]}  # fmt: skip


def test_items_controls_and_order() -> None:
    sample = {"damages": [{"damage": f"d{i}", "cell": "same|flat"} for i in range(90)]}
    items = plan_items(
        sample, [_cross(i) for i in range(200)], [_within(i) for i in range(50)], "s"
    )
    kinds = Counter(it["kind"] for it in items)
    assert kinds["cross"] == 90 and kinds["control"] == 10  # about a tenth controls
    flips = Counter(it["first_is_previous"] for it in items if it["kind"] == "cross")
    assert 25 < flips[True] < 65  # the order is drawn per item
    assert len({it["item_id"] for it in items}) == len(items)


def test_raters_are_balanced_and_never_twice() -> None:
    sample = {"damages": [{"damage": f"d{i}", "cell": "worse|up"} for i in range(60)]}
    items = plan_items(sample, [_cross(i) for i in range(60)], [], "s")
    plan = assign(items, ["R1", "R2", "R3", "R4"], "s")
    loads = [len(v) for v in plan.values()]
    assert sum(loads) == RATERS_PER_ITEM * len(items) and max(loads) - min(loads) <= 1
    for ids in plan.values():
        assert len(ids) == len(set(ids))


def test_checks_attention_in_every_file_and_repeats_in_the_last() -> None:
    sample = {"damages": [{"damage": f"d{i}", "cell": "same|flat"} for i in range(120)]}
    items = plan_items(
        sample, [_cross(i) for i in range(120)], [_within(i) for i in range(30)], "s"
    )
    plan = assign(items, ["R1", "R2"], "s")
    checks, files = lay_out(items, plan, "s")
    by_id = {it["item_id"]: it for it in (*items, *checks)}
    for rater, chunks in files.items():
        assert sum(len(c) for c in chunks) == len(plan[rater]) + sum(
            rater in c["raters"] for c in checks
        )
        for chunk in chunks:  # every file: its attention rows, the same photograph on both sides
            attention = [i for i in chunk if by_id[i]["kind"] == "attention"]
            assert len(attention) == ATTENTION_PER_FILE
            assert all(by_id[by_id[i]["of"]]["current"] == by_id[i]["photo"] for i in attention)
        repeats = [i for c in chunks for i in c if by_id[i]["kind"] == "repeat"]
        assert repeats and all(i in chunks[-1] for i in repeats)  # in the last file
        for i in repeats:
            source = by_id[by_id[i]["of"]]
            assert source["item_id"] in plan[rater]  # the same rater saw the original
            assert (
                by_id[i]["first_is_previous"] is not source["first_is_previous"]
            )  # sides swapped
        assert all(len(c) <= PER_FILE + ATTENTION_PER_FILE + len(repeats) for c in chunks)


# --- 2026-12-07: the key's new fields, the rater's reading, the Chubu stratum ---------------------


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": damage_type,
                       "degree": degree, "secondary": []}, ensure_ascii=False)  # fmt: skip


def _graded(i: int, unit: str, change: str, g0: str, g1: str, damage_type: str = "腐食") -> dict:
    return {**_cross(i), "unit": unit, "damage_type": damage_type, "change": change, "g0": g0,
            "g1": g1, "role": "confirm"}  # fmt: skip


def test_the_key_records_cohort_stratum_size_cluster_and_grades() -> None:
    cross = [_graded(i, f"u{i % 4}", "same", "b", "c") for i in range(30)]
    within = [{**_within(i), "unit": f"u{i}", "degree": "c"} for i in range(10)]
    sample = {"cells": {"same|flat": {"size": 500, "sampled": 27}},
              "damages": [{"damage": f"d{i}", "cell": "same|flat"} for i in range(27)]}  # fmt: skip
    items = plan_items(sample, cross, within, "s")
    by_damage = {it["damage"]: it for it in items}
    assert [it["item_id"] for it in items] == [f"C{i:04d}" for i in range(1, len(items) + 1)]
    order = sorted(by_damage, key=lambda d: salted_digest("s", "change-item", d))
    assert [by_damage[d]["item_id"] for d in order] == [it["item_id"] for it in items]  # as before
    c = by_damage["d3"]
    assert c["cohort"] == KANTO and c["stratum"] == "same|flat" and c["stratum_size"] == 500
    assert c["cluster"] == "u3" and c["recorded_grades"] == {"previous": "b", "current": "c"}
    assert "delta_v" not in c and "rater_answers" not in c  # no rater given
    assert "stratum_type_size" not in c  # nor N_{h,t}
    control = next(it for it in items if it["kind"] == "control")
    assert control["stratum_size"] is None and control["stratum"] == "control"
    assert control["recorded_grades"] == {"first": "c", "second": "c"}
    assert control["cluster"] == f"u{control['damage'][1:]}"


def test_the_rater_reading_and_the_cell_check() -> None:
    cross = [_graded(0, "u0", "same", "b", "b")]
    rater = Rater({"prev:p0": _answer("腐食", "b"), "cur:c0": _answer("腐食", "e")},
                  {"prev:p0": [_answer("防食機能の劣化", "c"), _answer("腐食", "b")],
                   "cur:c0": [_answer("腐食", "e"), "not json"]})  # fmt: skip
    sample = {"cells": {"same|up": {"size": 1}}, "damages": [{"damage": "d0", "cell": "same|up"}]}
    (item,) = [it for it in plan_items(sample, cross, [], "s", rater=rater, threshold=0.48)
               if it["kind"] == "cross"]  # fmt: skip
    previous = (0.25 + 1 / 3 + 0.25) / 3  # coating c counts on its own scale (the audit's rule)
    assert math.isclose(item["visible_severity"]["previous"], previous)
    assert math.isclose(item["visible_severity"]["current"], 1.0)  # the unparsed answer left out
    assert math.isclose(item["delta_v"], 1.0 - previous)  # above 0.48: up
    assert item["rater_answers"] == {"previous": {"腐食": 2, "防食機能の劣化": 1},
                                     "current": {"unparsed": 1, "腐食": 2}}  # fmt: skip
    assert item["stratum_type_size"] == 1  # the cell's one damage, of this type
    no_damage = Rater({**rater.greedy, "cur:c0": _answer("損傷なし", "a")}, {})
    assert answer_types(no_damage, "cur:c0") == {"損傷なし": 1}
    wrong = {**sample, "damages": [{"damage": "d0", "cell": "same|flat"}]}
    with pytest.raises(ValueError, match="does not match the rater"):
        plan_items(wrong, cross, [], "s", rater=rater, threshold=0.48)


def _chubu_world() -> tuple[list[dict], list[dict], Rater]:
    """40 Chubu damages: 16 unchanged and flat, 13 worse and up, 11 better and down."""
    cross, greedy = [], {}
    for i in range(40):
        change, g0, g1 = (("same", "c", "c"), ("worse", "b", "e"), ("better", "e", "b"))[
            0 if i < 16 else (1 if i < 29 else 2)
        ]
        cross.append(_graded(i, f"cu{i % 6}", change, g0, g1))
        greedy[f"prev:p{i}"], greedy[f"cur:c{i}"] = _answer("腐食", g0), _answer("腐食", g1)
    within = [
        {**_within(i), "unit": f"cu{i % 6}", "degree": "c", "role": "confirm"} for i in range(15)
    ]
    return cross, within, Rater(greedy, {})


def test_the_chubu_draw_is_the_audit_draw_with_its_own_salt_and_floor() -> None:
    cross, within, rater = _chubu_world()
    sample = draw_chubu_sample(cross, within, rater, CHUBU_THRESHOLD, "chubu-salt")
    assert sample["cohort"] == "chubu" and sample["per_cell"] == CHUBU_PER_CELL == 10
    assert sample["cells"] == {"better|down": {"size": 11, "sampled": 10},
                               "same|flat": {"size": 16, "sampled": 10},
                               "worse|up": {"size": 13, "sampled": 10}}  # fmt: skip
    audit = expert_sample(cross, rater, CHUBU_THRESHOLD, 10, "chubu-salt")
    assert [(d["damage"], d["cell"]) for d in sample["damages"]] == [
        (d["damage"], d["cell"]) for d in audit["damages"]
    ]  # the same draw, in the order of salted_digest(salt, "expert-sample", damage)
    first_up = [d for d in sample["damages"] if d["cell"] == "worse|up"]
    assert all(math.isclose(d["delta_v"], 0.75) for d in first_up)
    assert len(sample["controls"]) == CHUBU_CONTROLS == 10
    assert (
        sample["controls"]
        == sorted(
            (w["damage"] for w in within),
            key=lambda d: salted_digest("chubu-salt", "change-control", d),
        )[:10]
    )
    other = draw_chubu_sample(cross, within, rater, CHUBU_THRESHOLD, "another-salt")
    assert [d["damage"] for d in other["damages"]] != [d["damage"] for d in sample["damages"]]


def test_chubu_items_join_the_kanto_workbooks_blinded() -> None:
    cross, within, rater = _chubu_world()
    chubu_sample = draw_chubu_sample(cross, within, rater, CHUBU_THRESHOLD, "t")
    kanto_sample = {"cells": {"same|flat": {"size": 900}},
                    "damages": [{"damage": f"d{i}", "cell": "same|flat"} for i in range(60)]}  # fmt: skip
    kanto_cross = [_graded(i, f"u{i % 5}", "same", "c", "c") for i in range(60)]
    kanto = cohort_items(kanto_sample, kanto_cross, [_within(i) for i in range(20)], "s")
    chubu = cohort_items(chubu_sample, cross, within, "t", cohort="chubu", n_controls=10,
                         rater=rater, threshold=chubu_sample["threshold"])  # fmt: skip
    items = number_items(kanto, chubu)
    cohorts = [it["cohort"] for it in items]
    assert Counter(cohorts) == {"kanto": 67, "chubu": 40}
    assert cohorts != sorted(cohorts)  # interleaved, not a block at the end
    assert all(it["item_id"].startswith("C") for it in items)  # the id does not tell the cohort
    alone = [it["damage"] for it in plan_items(kanto_sample, kanto_cross,
                                               [_within(i) for i in range(20)], "s")]  # fmt: skip
    assert [it["damage"] for it in items if it["cohort"] == "kanto"] == alone
    chubu_cross = [it for it in items if it["cohort"] == "chubu" and it["kind"] == "cross"]
    assert {it["stratum_size"] for it in chubu_cross if it["cell"] == "same|flat"} == {16}
    assert all(it["delta_v"] is not None and it["rater_answers"] for it in chubu_cross)
    assert "中部" not in context(chubu_cross[0]) and "関東" not in context(chubu_cross[0])
    plan = assign(items, ["R1", "R2", "R3"], "s")
    checks, _ = lay_out(items, plan, "s")
    by_id = {it["item_id"]: it for it in items}
    assert all(c["cohort"] == by_id[c["of"]]["cohort"] for c in checks if c["kind"] == "attention")
    wrong = {**chubu_sample, "controls": list(reversed(chubu_sample["controls"]))}
    with pytest.raises(ValueError, match="controls"):
        cohort_items(wrong, cross, within, "t", cohort="chubu", n_controls=10)


def test_the_chubu_pairs_are_pairs_main_never_pairs(tmp_path: Path) -> None:
    cross, within, _ = _chubu_world()
    for folder in ("pairs", "pairs_main"):
        write_jsonl_gz(tmp_path / "chubu_v1" / folder / "cross.jsonl.gz", cross)
        write_jsonl_gz(tmp_path / "chubu_v1" / folder / "within.jsonl.gz", within)
    with pytest.raises(ValueError, match="pairs_main"):
        read_chubu_pairs(tmp_path / "chubu_v1" / "pairs")
    got, _ = read_chubu_pairs(tmp_path / "chubu_v1" / "pairs_main")
    assert len(got) == 40
    assert len(read_chubu_pairs(tmp_path / "chubu_v1" / "pairs", allow_unfiltered=True)[0]) == 40
    write_jsonl_gz(tmp_path / "chubu_v1" / "pairs_main" / "cross.jsonl.gz",
                   [*cross, {**cross[0], "damage": "fit0", "role": "fit"}])  # fmt: skip
    with pytest.raises(ValueError, match="not confirm"):
        read_chubu_pairs(tmp_path / "chubu_v1" / "pairs_main")


def _dataset(
    root: Path, salt: str, tag: str, n_cross: int, n_within: int, *, half_b: bool
) -> None:
    """A tiny dataset in the layout change_study reads: SALT, pairs (and pairs_main for Chubu),
    golds, splits, the previous and current photographs, and the rater's answers."""
    units = [u for u in (f"{tag}u{i}" for i in range(400)) if not half_b or half(u, salt) == "B"][
        :5
    ]
    plan = (("same", "c", "c"), ("worse", "b", "e"), ("better", "e", "b"))
    cross, within, golds, splits, outputs = [], [], [], [], []

    def photo(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), (90, 90, 90)).save(path)

    def current(record_id: str) -> None:
        golds.append({"record_id": record_id, "image_hash": f"{tag}h{record_id}"})
        splits.append({"record_id": record_id, "split": "test"})
        photo(root / "export/test/images" / f"{tag}h{record_id}"[:2] / f"{tag}h{record_id}.jpg")

    for i in range(n_cross):
        change, g0, g1 = plan[i % 3]
        damage_type = "ひびわれ" if i % 4 == 0 else "腐食"
        prev, rec = f"{tag}p{i:03d}", f"{tag}c{i:03d}"
        cross.append({"damage": f"{tag}d{i:03d}", "unit": units[i % len(units)], "role": "confirm",
                      "damage_type": damage_type, "member_class": "主桁・主構", "material": "鋼",
                      "previous": [{"image_hash": prev}], "current": [{"record_id": rec}],
                      "g0": g0, "g1": g1, "change": change})  # fmt: skip
        photo(root / "pairs/images" / prev[:2] / f"{prev}.jpg")
        current(rec)
        outputs += [{"id": f"prev:{prev}", "completions": [_answer(damage_type, g0)]},
                    {"id": f"cur:{rec}", "completions": [_answer(damage_type, g1)]}]  # fmt: skip
    for i in range(n_within):
        ids = [f"{tag}w{i:03d}a", f"{tag}w{i:03d}b"]
        within.append({"damage": f"{tag}w{i:03d}", "unit": units[i % len(units)], "role": "confirm",
                       "damage_type": "腐食", "member_class": "主桁・主構", "material": "鋼",
                       "current": [{"record_id": r} for r in ids], "degree": "c"})  # fmt: skip
        for r in ids:
            current(r)
            outputs.append({"id": f"cur:{r}", "completions": [_answer("腐食", "c")]})
    (root / "SALT").write_text(salt + "\n", encoding="utf-8")
    for folder in ("pairs", "pairs_main") if not half_b else ("pairs",):
        write_jsonl_gz(root / folder / "cross.jsonl.gz", cross)
        write_jsonl_gz(root / folder / "within.jsonl.gz", within)
    write_jsonl_gz(root / "golds.jsonl.gz", golds)
    write_jsonl_gz(root / "splits.jsonl.gz", splits)
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval/e7.jsonl").write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in outputs) + "\n", encoding="utf-8"
    )


def test_build_mixes_the_chubu_draw_into_the_workbooks(tmp_path: Path) -> None:
    kanto, chubu, configs = tmp_path / "v1", tmp_path / "chubu_v1", tmp_path / "configs"
    _dataset(kanto, "kanto-salt", "k", 30, 6, half_b=True)
    _dataset(chubu, "chubu-salt", "t", 45, 14, half_b=False)
    configs.mkdir()
    for name, folder in (("audit.yaml", "v1"), ("audit_chubu.yaml", "chubu_v1")):
        (configs / name).write_text(f"root: ../{folder}\nraters:\n  E7:\n    greedy:\n"
                                    "      - eval/e7.jsonl\n", encoding="utf-8")  # fmt: skip
    chubu_audit = tmp_path / "chubu_audit.json"
    chubu_audit.write_text(json.dumps({"half": "all", "pairs": str(chubu / "pairs_main"),
                                       "raters": {"E7": {"threshold": 4 / 9}}}), encoding="utf-8")  # fmt: skip
    draw = tmp_path / "expert_sample_chubu_E7.json"
    common = ["--chubu-root", str(chubu), "--chubu-config", str(configs / "audit_chubu.yaml"),
              "--chubu-audit", str(chubu_audit)]  # fmt: skip
    with pytest.raises(ValueError, match="pairs_main"):
        change_study_main(
            ["--draw-chubu", str(draw), *common, "--chubu-pairs", str(chubu / "pairs")]
        )
    change_study_main(["--draw-chubu", str(draw), *common])
    drawn = json.loads(draw.read_text(encoding="utf-8"))
    assert drawn["threshold"] == 4 / 9 and len(drawn["controls"]) == 10
    assert all(v["sampled"] == min(v["size"], 10) for v in drawn["cells"].values())
    with pytest.raises(SystemExit, match="made once"):
        change_study_main(["--draw-chubu", str(draw), *common])
    # Kanto: the audit's draw on half B, and its audit.json with E7's noise floor
    kanto_rater = read_rater(configs / "audit.yaml", "E7")
    k_cross = [r for r in read_jsonl_gz(kanto / "pairs/cross.jsonl.gz")
               if half(r["unit"], "kanto-salt") == "B"]  # fmt: skip
    k_sample = tmp_path / "expert_sample_E7.json"
    k_sample.write_text(json.dumps(expert_sample(k_cross, kanto_rater, 0.48, 35, "kanto-salt")),
                        encoding="utf-8")  # fmt: skip
    k_audit = tmp_path / "audit.json"
    k_audit.write_text(
        json.dumps({"half": "B", "raters": {"E7": {"threshold": 0.48}}}), encoding="utf-8"
    )
    out = tmp_path / "study"
    change_study_main(["--root", str(kanto), "--sample", str(k_sample), "--raters", "R1", "R2", "R3",
                       "--out-dir", str(out), "--rater-config", str(configs / "audit.yaml"),
                       "--audit-json", str(k_audit), "--chubu-sample", str(draw), *common])  # fmt: skip
    key = [json.loads(x) for x in (out / "key.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    items = [k for k in key if k["kind"] in ("cross", "control")]
    assert manifest["cohorts"]["kanto"]["items"] == {"cross": 30, "control": 3}
    assert manifest["cohorts"]["chubu"]["items"] == {"cross": 30, "control": 10}
    assert manifest["chubu"]["sample"]["sha256"] == hashlib.sha256(draw.read_bytes()).hexdigest()
    assert manifest["boundary_items"] == sum(
        k["damage_type"] in ("腐食", "防食機能の劣化") for k in items
    )
    for k in items:
        assert k["cohort"] in ("kanto", "chubu") and k["cluster"] and k["recorded_grades"]
        if k["kind"] == "cross":
            assert k["stratum"] == k["cell"] and k["stratum_size"] >= 1
            assert k["delta_v"] is not None and set(k["rater_answers"]) == {"previous", "current"}
    sizes = {c: v["size"] for c, v in drawn["cells"].items()}
    assert all(k["stratum_size"] == sizes[k["cell"]] for k in items
               if k["cohort"] == "chubu" and k["kind"] == "cross")  # fmt: skip
    # N_{h,t}: the first phase counted per type, as expert_sample cuts the cells (both cohorts)
    c_cross = read_jsonl_gz(chubu / "pairs_main/cross.jsonl.gz")
    for cohort, pairs in (("kanto", k_cross), ("chubu", c_cross)):
        for k in (k for k in items if k["cohort"] == cohort and k["kind"] == "cross"):
            same_type = [r for r in pairs if r["damage_type"] == k["damage_type"]]
            cells = expert_sample(
                same_type,
                kanto_rater
                if cohort == "kanto"
                else read_rater(configs / "audit_chubu.yaml", "E7"),
                0.48 if cohort == "kanto" else 4 / 9,
                0,
                "",
            )["cells"]
            assert k["stratum_type_size"] == cells[k["cell"]]["size"] <= k["stratum_size"]
    assert all("stratum_type_size" not in k for k in items if k["kind"] == "control")
    assert len(manifest["files"]) == len(list((out / "workbooks").glob("*.xlsx")))
    shown = {k["item_id"]: k["damage_type"] for k in key}
    rows = 0
    for path in sorted((out / "workbooks").glob("*.xlsx")):
        ws = load_workbook(path)["評価"]
        for row in range(2, ws.max_row + 1):
            item_id = ws[f"A{row}"].value
            if item_id is None:
                continue
            rows += 1
            asked = shown[item_id] in ("腐食", "防食機能の劣化")
            assert (ws[f"J{row}"].value is None) is asked  # Q6 open only where it is asked
            assert ws[f"J{row}"].protection.locked is not asked
    assert rows == sum(manifest["raters"].values())


def test_the_key_records_the_cell_by_type_population() -> None:
    """N_{h,t} counts every first-phase damage of the cell and type (not only the drawn ones), cut
    as ``expert_sample`` cuts the cells: a pair without a readable answer is in no cell."""
    cross, greedy = [], {}
    for i in range(30):
        change, g0, g1 = (("same", "c", "c"), ("worse", "b", "e"))[i % 2]
        damage_type = "ひびわれ" if i % 3 == 0 else "腐食"
        cross.append(_graded(i, f"u{i % 4}", change, g0, g1, damage_type))
        greedy[f"prev:p{i}"] = _answer(damage_type, g0)
        greedy[f"cur:c{i}"] = _answer(damage_type, g1) if i != 4 else "not json"  # d4: no cell
    rater = Rater(greedy, {})
    sample = expert_sample(cross, rater, 0.48, 4, "s")
    assert sum(v["size"] for v in sample["cells"].values()) == 29
    by_type = stratum_type_sizes(cross, rater, 0.48)
    expected: Counter = Counter()
    for r in cross:
        if r["damage"] != "d4":
            expected[
                (f"{r['change']}|{'up' if r['change'] == 'worse' else 'flat'}", r["damage_type"])
            ] += 1
    assert {(c, t): n for c, v in by_type.items() for t, n in v.items()} == dict(expected)
    assert {c: sum(v.values()) for c, v in by_type.items()} == {
        c: v["size"] for c, v in sample["cells"].items()}  # fmt: skip
    items = plan_items(sample, cross, [], "s", rater=rater, threshold=0.48)
    assert len(items) == 8
    for it in items:
        assert it["stratum_type_size"] == by_type[it["cell"]][it["damage_type"]]
        assert it["stratum_type_size"] < it["stratum_size"]  # the two types share each cell
    # the draw's cells keep their schema: size and sampled only
    assert all(set(v) == {"size", "sampled"} for v in sample["cells"].values())
    # without the rater or the floor, nothing is counted
    assert all("stratum_type_size" not in it for it in plan_items(sample, cross, [], "s"))
    assert all(
        "stratum_type_size" not in it for it in plan_items(sample, cross, [], "s", rater=rater)
    )
    # a sample whose N_h is not this population is refused
    wrong = {**sample, "cells": {**sample["cells"], "same|flat": {"size": 99, "sampled": 4}}}
    with pytest.raises(ValueError, match="99 damages in the sample"):
        plan_items(wrong, cross, [], "s", rater=rater, threshold=0.48)
