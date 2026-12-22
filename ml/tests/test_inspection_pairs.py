"""Pairs of photographs of one damage: across two inspections and within one."""

import json
from typing import Any

import pytest

from cgm_ml.datasets.inspection_pairs import (
    CONFIRM,
    FIT,
    Bridge,
    build,
    change,
    check_rows,
    history_rows,
    input_image,
    multiview_rows,
    photo_rows,
    previous_rows,
    recorded_type,
    training_rows,
)

SALT = "test-salt"


def _record(photo: str, kubun: str, degree: str, previous: str = "", **kw: Any) -> dict[str, Any]:
    return {
        "bridge_id": kw.get("bridge", "B1"), "span": 1, "span_division": 1, "member_code": "Mg",
        "element_number": kw.get("element", "0101"), "damage_code": kw.get("code", "01"),
        "damage_type": kw.get("damage_type", "腐食"), "damage_name": kw.get("name", "腐食"),
        "kubun": kubun, "photo": photo, "photo_status": "resolved", "photo_number": kw.get("n", 1),
        "filename": photo.rsplit("/", 1)[-1], "shot_date": kw.get("shot", "20240601"),
        "degree": degree, "previous_degree": previous,
    }  # fmt: skip


def _gold(photo: str, degree: str, previous: str | None, record_id: str) -> dict[str, Any]:
    return {"photo": photo, "record_id": record_id, "image_hash": record_id + "h", "office": "01",
            "inspection_year": 2024, "damage_type": "腐食", "member_class": "主桁・主構",
            "material": "鋼", "diagnosis": "Ⅱ", "degree": degree, "previous_degree": previous,
            "progression": None}  # fmt: skip


def _fixture() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    records = [
        # damage 1: one current photo (d, previously c) and a previous photo -> cross, worse
        _record("p/cur1.jpg", "0", "d", "c"),
        _record("p/prev1.jpg", "1", "d", shot="20190601", n=2),
        # damage 2: two current photos of one grade (within) and a previous photo -> cross, same
        _record("p/cur2a.jpg", "0", "c", "c", element="0102"),
        _record("p/cur2b.jpg", "0", "c", "c", element="0102", n=2),
        _record("p/prev2.jpg", "1", "c", element="0102", shot="20190601", n=3),
        # damage 3: two current photos of different grades -> ambiguous, not cross, not within
        _record("p/cur3a.jpg", "0", "c", "c", element="0103"),
        _record("p/cur3b.jpg", "0", "e", "c", element="0103", n=2),
        _record("p/prev3.jpg", "1", "c", element="0103", shot="20190601", n=3),
        # damage 4: graded a now (repaired), the extracted type is "no damage" -> cross, better
        _record("p/cur4.jpg", "0", "a", "e", element="0104", damage_type="損傷なし", name="腐食"),
        _record("p/prev4.jpg", "1", "a", element="0104", shot="20190601", n=2),
    ]
    golds = {
        "p/cur1.jpg": _gold("p/cur1.jpg", "d", "c", "r1"),
        "p/cur2a.jpg": _gold("p/cur2a.jpg", "c", "c", "r2a"),
        "p/cur2b.jpg": _gold("p/cur2b.jpg", "c", "c", "r2b"),
        "p/cur3a.jpg": _gold("p/cur3a.jpg", "c", "c", "r3a"),
        "p/cur3b.jpg": _gold("p/cur3b.jpg", "e", "c", "r3b"),
        "p/cur4.jpg": _gold("p/cur4.jpg", "a", "e", "r4"),
    }
    assignment = {g["record_id"]: {"split": "train" if g["record_id"] != "r4" else "test_id",
                                   "unit": "u1"} for g in golds.values()}  # fmt: skip
    return records, golds, assignment


def test_cross_and_within_damages() -> None:
    records, golds, assignment = _fixture()
    karte = {"B1": Bridge(1980, "A", "道路橋", "1次", None, None)}
    cross, within, stats = build(records, golds, assignment, karte, SALT)
    by_change = {r["change"]: r for r in cross}
    assert set(by_change) == {"worse", "same", "better"}  # damages 1, 2 and 4
    assert stats["cross_ambiguous_instances"] == 1  # damage 3
    assert by_change["worse"]["g0"] == "c" and by_change["worse"]["g1"] == "d"
    assert by_change["better"]["damage_type"] == "腐食"  # kept its type although graded a now
    assert by_change["worse"]["bridge_age"] == 44
    assert by_change["worse"]["years_between_photos"] == 5.0
    assert [len(r["current"]) for r in within] == [2]  # damage 2 only (damage 3 mixes grades)
    assert "B1" not in str(cross) and "B1" not in str(within)  # bridges are hashed


def test_role_follows_the_unit() -> None:
    records, golds, assignment = _fixture()
    for g in golds.values():
        assignment[g["record_id"]]["split"] = "test_id"
    cross, _, _ = build(records, golds, assignment, {}, SALT)
    assert {r["role"] for r in cross} == {CONFIRM}
    for g in golds.values():
        assignment[g["record_id"]]["split"] = "train"
    cross, _, _ = build(records, golds, assignment, {}, SALT)
    assert {r["role"] for r in cross} == {FIT}


def test_photo_rows_point_at_the_cached_images() -> None:
    records, golds, assignment = _fixture()
    cross, within, _ = build(records, golds, assignment, {}, SALT)
    rows = photo_rows(cross, within, golds, assignment)
    ids = {r["id"] for r in rows}
    assert "cur:r1" in ids and any(i.startswith("prev:") for i in ids)
    cur = next(r for r in rows if r["id"] == "cur:r1")
    assert cur["images"] == ["../export/train/images/r1/r1h.jpg"]


def test_change_and_recorded_type() -> None:
    assert change("腐食", "c", "d") == "worse"
    assert change("腐食", "e", "a") == "better"
    assert change("うき", "e", "e") == "same"
    assert recorded_type({"damage_type": "損傷なし", "damage_name": "亀裂"}) == "亀裂"
    assert recorded_type({"damage_type": "損傷なし", "damage_name": "NON"}) is None


def test_previous_rows_ask_what_the_current_photo_asks() -> None:
    records, golds, assignment = _fixture()
    cross, _, _ = build(records, golds, assignment, {}, SALT)
    gold = (
        '{"damage_type": "腐食", "degree": "d", "secondary": [], "input_text": "部材: 主桁（鋼）"}'
    )
    export_rows = {g["record_id"]: {"id": g["record_id"], "messages": [{"role": "user",
                   "content": f"<image>\n{g['record_id']}"}], "setting": "PM", "gold": gold,
                   "images": [f"images/{g['record_id']}.jpg"]} for g in golds.values()}  # fmt: skip
    rows = previous_rows(cross, golds, export_rows)
    assert len(rows) == 3  # one previous photograph for each of the three cross damages
    worse = next(r for r in rows if r["meta"]["damage"] == next(
        c["damage"] for c in cross if c["change"] == "worse"))  # fmt: skip
    assert worse["messages"][0]["content"].endswith("r1")  # damage 1's current photo's prompt
    assert '"degree": "c"' in worse["gold"]  # the previous record is the reference
    better = next(r for r in rows if '"degree": "e"' in r["gold"])
    assert better["images"][0].startswith("images/")
    check = check_rows(cross, golds, export_rows, assignment, SALT, n=10)
    assert all(r["id"].startswith("cur:") for r in check)
    assert all(r["images"][0].startswith("../test_id/") for r in check)  # damage 4's unit only


def test_history_rows_show_the_previous_photograph_first() -> None:
    records, golds, assignment = _fixture()
    for g in golds.values():
        g.update({"secondary": [], "finding": "主桁に腐食が見られる。", "member": "主桁",
                  "previous_note": None, "has_finding": True, "is_hard_negative": False,
                  "paper1_deep_gold": False, "window_flag": "in_window",
                  "progression_source": None, "bridge_id": "B1"})  # fmt: skip
    for a in assignment.values():
        a.update({"eval_core": False, "train_nn_dhash_bits": None})
    cross, _, _ = build(records, golds, assignment, {}, SALT)
    baselines: dict = {}
    sft, evaluation, without = history_rows(cross, golds, assignment, SALT, baselines)
    assert [len(baselines[k]) for k in ("PM", "PMR")] == [len(evaluation)] * 2
    assert all(len(r["images"]) == 1 for r in baselines["PM"] + baselines["PMR"])
    assert sft and evaluation  # damages 1-2 are fit (train), damage 4 confirm (test_id)
    assert len(without) == len(evaluation)  # each evaluation row once without the record
    assert all("前回点検: 損傷程度" not in r["messages"][1]["content"] for r in without)
    assert all("前回点検: 損傷程度" in r["messages"][1]["content"] for r in evaluation)
    assert all(r["meta"]["previous_record"] for r in evaluation)
    for row in sft + evaluation + without:
        assert row["setting"] == "PMRP" and len(row["images"]) == 2
        assert row["images"][0].startswith("../pairs_previous/images/")
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        assert user.count("<image>") == 2
    assert all(row["messages"][-1]["role"] == "assistant" for row in sft)
    assert all(row["messages"][-1]["role"] == "user" for row in evaluation)


def test_training_rows_give_every_row_one_schema() -> None:
    main = [json.dumps({"id": "m1", "images": ["images/aa/m1.jpg"],
                        "meta": {"split": "train", "cluster": "u1"}})]  # fmt: skip
    history = [{"id": "h1", "images": ["../pairs_previous/images/bb/p1.jpg", "../train/images/aa/m1.jpg"],
                "meta": {"cluster": "u2", "damage": "d1", "change": "worse", "role": "fit",
                         "previous_record": False, "split": "train"}}]  # fmt: skip
    rows = [json.loads(line) for line in training_rows(main, history)]
    assert [list(r["meta"]) for r in rows] == [["split", "cluster"]] * 2  # the main rows' keys
    assert rows[1]["images"] == ["images/bb/p1.jpg", "images/aa/m1.jpg"]
    assert rows[1]["meta"] == {"split": "train", "cluster": "u2"}
    assert input_image("../train/images/aa/x.jpg") == "images/aa/x.jpg"
    with pytest.raises(ValueError, match="not a previous or train image"):
        input_image("../test_id/images/aa/x.jpg")


def test_multiview_rows_show_two_photographs_of_one_damage() -> None:
    _, golds, assignment = _fixture()
    for g in golds.values():
        g.update({"secondary": [], "finding": "主桁に腐食が見られる。", "member": "主桁",
                  "previous_note": None, "has_finding": True, "is_hard_negative": False,
                  "paper1_deep_gold": False, "window_flag": "in_window",
                  "progression_source": None, "bridge_id": "B1"})  # fmt: skip
    for a in assignment.values():
        a.update({"eval_core": False, "train_nn_dhash_bits": None})
    for rid in ("r3a", "r3b"):
        assignment[rid]["split"] = "test_id"
    two = [
        {"photo": "p/cur2a.jpg", "record_id": "r2a"},
        {"photo": "p/cur2b.jpg", "record_id": "r2b"},
    ]
    within = [
        {"damage": "w1", "role": FIT, "current": two},
        {"damage": "w2", "role": CONFIRM, "current": [{"photo": "p/cur3a.jpg", "record_id": "r3a"},
                                                      {"photo": "p/cur3b.jpg", "record_id": "r3b"}]},
        {"damage": "w3", "role": FIT, "current": two[:1]},  # one photograph: no pair
    ]  # fmt: skip
    singles: dict = {}
    sft, evaluation = multiview_rows(within, golds, assignment, SALT, singles)
    assert [r["id"] for r in sft] == ["mv:w1"] and [r["id"] for r in evaluation] == ["mv:w2"]
    for row in sft + evaluation:
        assert row["setting"] == "PMV" and len(row["images"]) == 2
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        assert user.count("<image>") == 2 and "同じ損傷を同じ点検で撮った写真" in user
    assert {i.rsplit("/", 1)[-1] for i in sft[0]["images"]} == {"r2ah.jpg", "r2bh.jpg"}
    assert all(i.startswith("../train/images/") for i in sft[0]["images"])
    assert all(i.startswith("../test_id/images/") for i in evaluation[0]["images"])
    assert sft[0]["messages"][-1]["role"] == "assistant"
    assert evaluation[0]["messages"][-1]["role"] == "user"
    assert sorted(r["id"] for r in singles["PM"]) == ["r3a", "r3b"]
    assert all(len(r["images"]) == 1 and r["setting"] == "PM" for r in singles["PM"])
