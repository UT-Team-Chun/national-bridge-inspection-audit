"""National S1 pairs from synthetic photograph blocks (no real record)."""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from cgm_ml.datasets import xroad_pairs
from cgm_ml.datasets.xroad_pairs import (
    build,
    main,
    member_line,
    number,
    photo_id,
    record_reasons,
    rows,
    units,
)

A, B, FAR = "35.00000,139.00000", "35.00100,139.00100", "36.00000,140.00000"
NEAR_OTHER_OFFICE = "35.00150,139.00150"
SALT = "test-salt"


def _block(bridge: str, no: str, grade: str, **extra: Any) -> dict[str, Any]:
    previous_no = extra.pop("previous_no", None)
    digest = extra.pop("sha", f"{bridge}|{no}")
    return {"bridge": bridge, "page": 1, "span": "1", "photo_no": no, "member": "主桁",
            "member_code": "Mg", "material": "S", "element_no": "0101", "damage_type": "腐食",
            "grade": grade, "previous_grade": extra.pop("previous_grade", "c"),
            "date": extra.pop("date", "2019-09-02" if previous_no is not None else "2024-10-05"),
            "previous_no": previous_no, "placeholder": False, "image_inline": False,
            "image": f"images/{abs(hash(digest)) % 10**8}.jpeg", "image_sha256": digest,
            **extra}  # fmt: skip


def _cross(
    blocks: list[dict[str, Any]], places: dict[str, Any] | None = None
) -> list[tuple[str, str, str]]:
    cross, _, _ = build(blocks, places or {}, SALT)
    return [(c["g0"], c["g1"], c["change"]) for c in cross]


def test_cross_within_and_no_damage() -> None:
    blocks = [
        _block(A, "1", "d"), _block(A, "2", "d"), _block(A, "前回-5", "c", previous_no="5"),
        _block(FAR, "5", "a", damage_type="NON", element_no="0401"),
        _block(FAR, "6", "a", damage_type="NON", element_no="0401"),
        _block(FAR, "前回-7", "a", damage_type="NON", element_no="0401", previous_no="7"),
    ]  # fmt: skip
    cross, within, stats = build(blocks, {}, SALT)
    assert [(c["g0"], c["g1"], c["change"]) for c in cross] == [("c", "d", "worse")]
    assert [(w["damage_type"], w["degree"]) for w in within] == [("腐食", "d"), (None, "a")]
    assert stats["cross"] == 1
    out = json.dumps([cross, within], ensure_ascii=False)
    assert A not in out  # bridges, damages and units are salted hashes
    assert FAR not in out


def test_a_placeholder_record_counts_for_the_agreement() -> None:
    blocks = [
        _block(A, "1", "d"), _block(A, "2", "c", placeholder=True, image=None, date=""),
        _block(A, "前回-1", "c", previous_no="1"),
    ]  # fmt: skip
    cross, _, stats = build(blocks, {}, SALT)
    assert cross == []
    assert stats["cross_ambiguous_instances"] == 1


def test_records_and_photographs_the_qc_rules_would_not_keep() -> None:
    # a current photograph shot in 2019 (over 400 days outside FY2024) is not a current record
    old = [_block(A, "1", "d", date="2019-09-02"), _block(A, "前回-1", "c", previous_no="1")]
    assert _cross(old) == []
    assert record_reasons(old[0]) == ["shot_date_far_outside_window"]
    # concrete cracking on a steel member breaks G3
    assert "G3_material" in record_reasons(_block(A, "1", "c", damage_type="ひびわれ"))
    # the current block holds the previous photograph's bytes: that photograph is not used
    same = [_block(A, "1", "d", sha="x"), _block(A, "前回-1", "c", previous_no="1", sha="x")]
    cross, _, stats = build(same, {}, SALT)
    assert cross == []
    assert stats["current_photos_equal_to_previous"] == 1
    assert stats["cross_without_usable_photographs"] == 1
    # a stand-in image (five blocks or more) and an image on two bridges are not photographs
    stand_in = [_block(A, str(i), "d", sha="s", element_no=f"0{i}01") for i in range(1, 6)]
    shared = [_block(A, "9", "d", sha="t", element_no="0901"), _block(B, "9", "d", sha="t")]
    _, _, stats = build(stand_in + shared, {}, SALT)
    assert stats["photo_not_used stand_in"] == 5  # noqa: PLR2004
    assert stats["photo_not_used image_on_two_bridges"] == 2  # noqa: PLR2004


def test_typed_grade_a_is_a_repair_and_photographs_go_in_number_order() -> None:
    blocks = [
        _block(A, "10", "a"), _block(A, "9", "a"),
        _block(A, "前回-12", "c", previous_no="12"), _block(A, "前回-3", "c", previous_no="3"),
    ]  # fmt: skip
    cross, _, _ = build(blocks, {}, SALT)
    assert [(c["damage_type"], c["change"]) for c in cross] == [("腐食", "better")]
    name, material, _ = member_line(blocks[0])
    assert cross[0]["current"][0]["record_id"] == photo_id(f"{A}|9", name, material)
    assert cross[0]["previous"][0]["image_hash"] == photo_id(f"{A}|前回-3", name, material)
    assert number(blocks[0]) > number(blocks[1])


def test_units_as_the_kanto_splits() -> None:
    places = {A: {"office": "x", "name": "a橋(上り)"}, B: {"office": "x", "name": "b橋"},
              NEAR_OTHER_OFFICE: {"office": "y", "name": "c橋"},
              FAR: {"office": "x", "name": "a橋(下り)"}}  # fmt: skip
    u = units([A, B, NEAR_OTHER_OFFICE, FAR], places)
    assert u[A] == u[B] == u[NEAR_OTHER_OFFICE]  # within 300 m, chained, any office
    assert u[FAR] == u[A]  # one office, one name stem
    v = units([A, FAR], {A: {"office": None, "name": "a橋"}, FAR: {"office": None, "name": "a橋"}})
    assert v[A] != v[FAR]  # bridges without an office never match by name
    assert units([A, FAR], {}, shared=[[A, FAR]])[FAR] == A  # a shared image joins


def test_member_line_from_code_and_material() -> None:
    name, material, member_class = member_line(
        {"member_code": "Mg", "material": "C", "member": "x"}
    )
    assert name == "主桁"
    assert material is not None
    assert material.value == "コンクリート"
    assert member_class is not None
    assert member_line({"member_code": "", "material": "X", "member": "高欄"})[:2][0] == "高欄"
    assert member_line({"member_code": "", "material": "", "member": "高欄"})[1] is None


def test_rows_ask_every_photograph_of_a_damage_with_its_member_line() -> None:
    blocks = [_block(A, "1", "d"), _block(A, "前回-5", "c", previous_no="5")]
    cross, within, _ = build(blocks, {}, SALT)
    current, previous, sources = rows(cross, within)
    assert [r["id"] for r in current] == [f"cur:{cross[0]['current'][0]['record_id']}"]
    assert [r["id"] for r in previous] == [f"prev:{cross[0]['previous'][0]['image_hash']}"]
    assert all(r["setting"] == "PM" for r in current + previous)
    assert "主桁" in current[0]["messages"][-1]["content"]
    assert json.loads(previous[0]["gold"])["degree"] == "c"
    assert set(sources) == {current[0]["id"], previous[0]["id"]}


def _write(folder: Path, blocks: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    for b in blocks:
        (folder / b["image"]).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1600, 1200), "gray").save(folder / b["image"], "JPEG")
    with gzip.open(folder / "blocks.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(b, ensure_ascii=False) + "\n" for b in blocks)
    (folder / "manifest.json").write_text(json.dumps(manifest))


def test_main_writes_pairs_rows_and_cached_images(tmp_path: Path) -> None:
    blocks = [_block(A, "1", "d"), _block(A, "前回-5", "c", previous_no="5")]
    _write(tmp_path, blocks, {"set": "kanto"})
    main(["--photos", str(tmp_path), "--salt", str(tmp_path / "SALT"), "--shards"])
    stats = json.loads((tmp_path / "pairs/stats.json").read_text())
    assert stats["cross"] == 1
    assert stats["shards_current"] == stats["shards_previous"] == 1
    assert (tmp_path / "export/current/shards/SHA256SUMS").read_text().count("images-") == 1
    assert stats["images_cached_current"] == 1
    assert stats["images_cached_previous"] == 1
    row = json.loads((tmp_path / "export/previous/rows.jsonl").read_text().splitlines()[0])
    with Image.open(tmp_path / "export/previous" / row["images"][0]) as image:
        assert max(image.size) == 1280  # noqa: PLR2004 - as the bureau archive's photographs are cached
    assert (tmp_path / "SALT").read_text().strip()


def test_the_registry_set_needs_the_offices_and_the_final_salt(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _write(tmp_path, [_block(A, "1", "d")], {"set": "registry"})
    (tmp_path / "offices.json").write_text(
        json.dumps({A: {"office": "x", "name": "a橋", "area": "東北"}})
    )
    with pytest.raises(SystemExit):
        main(["--photos", str(tmp_path), "--salt", str(tmp_path / "SALT")])
    with pytest.raises(SystemExit):  # no salt file: the registry set makes none
        main(["--photos", str(tmp_path), "--salt", str(tmp_path / "SALT"),
              "--offices", str(tmp_path / "offices.json")])  # fmt: skip
    (tmp_path / "SALT").write_text("fixed\n")
    final = tmp_path / "final.json"
    monkeypatch.setattr(xroad_pairs, "FINAL", final)
    final.write_text(json.dumps({"salt_sha256": "another"}))
    with pytest.raises(SystemExit):  # a salt other than the one made final
        main(["--photos", str(tmp_path), "--salt", str(tmp_path / "SALT"),
              "--offices", str(tmp_path / "offices.json")])  # fmt: skip
    salt_sha = hashlib.sha256(b"fixed\n").hexdigest()
    code = "ml/src/cgm_ml/datasets/xroad_pairs.py"
    final.write_text(json.dumps({"salt_sha256": salt_sha, "code_sha256": {code: "0" * 64}}))
    with pytest.raises(SystemExit):  # the code differs from the code made final
        main(["--photos", str(tmp_path), "--salt", str(tmp_path / "SALT"),
              "--offices", str(tmp_path / "offices.json")])  # fmt: skip
    digest = hashlib.sha256((xroad_pairs.REPO / code).read_bytes()).hexdigest()
    final.write_text(json.dumps({"salt_sha256": salt_sha, "code_sha256": {code: digest}}))
    main(["--photos", str(tmp_path), "--salt", str(tmp_path / "SALT"),
          "--offices", str(tmp_path / "offices.json")])  # fmt: skip
    stats = json.loads((tmp_path / "pairs/stats.json").read_text())
    assert stats["salt_sha256"] == hashlib.sha256(b"fixed\n").hexdigest()


def test_within_needs_every_kept_record_of_one_grade() -> None:
    usable = [_block(A, "1", "d"), _block(A, "2", "d")]
    stand_in = [_block(A, str(i), "c", sha="s", element_no="0101") for i in range(3, 8)]
    _, within, _ = build(usable + stand_in, {}, SALT)
    assert within == []  # a record at c whose image is a stand-in still counts, as in the bureau archive
