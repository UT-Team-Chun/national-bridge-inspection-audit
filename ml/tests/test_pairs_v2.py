"""Pairs v2: the earlier inspection's own photographs, joined to the element panel's keys."""

import json
import unicodedata
from pathlib import Path
from typing import Any

from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz, write_jsonl_gz
from cgm_ml.datasets.pairs_v2 import main, previous_hash

SALT = "s"
BID = "B000000000000001"
FOLDER = f"01X/02_ARCHIVE/定期点検/Image/{BID}橋"


def _damage(element: str, code: str = "01", bridge: str = BID) -> str:
    return salted_digest(SALT, "damage", bridge, "1", "0", "Mg", element, code)[:16]


def _panel_row(element: str, coverage: float = 1.0, bridge: str = BID) -> dict[str, Any]:
    return {"damage": _damage(element, bridge=bridge), "bridge": "b1", "unit": "u1", "role": "fit",
            "office": "01", "damage_type": "腐食", "damage_code": "01", "member_code": "Mg",
            "material": "S", "key_coverage": coverage,
            "previous": {"grade": "c"}, "current": {"grade": "d"}}  # fmt: skip


def _tbl_prev_photos(element: str, name: str, bridge: str = BID, code: str = "1") -> dict[str, Any]:
    return {"橋梁管理番号": bridge, "径間番号": "1", "径間分割番号": "0", "部材種別Ｃ": "Mg",
            "要素番号": element, "損傷の種類Ｃ": code, "ファイル名": name,
            "撮影年月日": "20190601", "損傷程度": "c"}  # fmt: skip


def _record(element: str, name: str, kubun: str = "0") -> dict[str, Any]:
    return {"bridge_id": BID, "span": "1", "span_division": "0", "member_code": "Mg",
            "element_number": element, "damage_code": "01", "kubun": kubun,
            "photo": f"{FOLDER}/cur_photos/{name}", "photo_status": "resolved",
            "shot_date": "20240601"}  # fmt: skip


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "v1"
    (root / "raw" / "01").mkdir(parents=True)
    (root / "SALT").write_text(SALT + "\n", encoding="utf-8")
    write_jsonl_gz(root / "raw" / "01" / "tbl_prev_photos.jsonl.gz", [
        _tbl_prev_photos("0101", "a.jpg"), _tbl_prev_photos("0101", "b.jpg"), _tbl_prev_photos("0101", "a.jpg"),
        _tbl_prev_photos("0101", " "),  # no file
        _tbl_prev_photos("0909", "z.jpg"),  # a key the panel does not hold
        _tbl_prev_photos("0102", "c.jpg"),  # on a bridge with low coverage (left out of the panel read)
        _tbl_prev_photos("0101", "y.jpg", bridge="B000000000000009"),  # no bridge folder known
    ])  # fmt: skip
    write_jsonl_gz(root / "records" / "01.jsonl.gz",
                   [_record("0101", "now.jpg"), _record("0101", "zen.jpg", kubun="1")])  # fmt: skip
    write_jsonl_gz(root / "golds.jsonl.gz",
                   [{"photo": f"{FOLDER}/cur_photos/now.jpg", "record_id": "r1",
                     "image_hash": "abcd1234"}])  # fmt: skip
    write_jsonl_gz(root / "splits.jsonl.gz", [{"record_id": "r1", "split": "train", "unit": "u1"}])
    write_jsonl_gz(root / "panel" / "elements.jsonl.gz",
                   [_panel_row("0101"), _panel_row("0102", coverage=0.5),
                    _panel_row("0101", bridge="B000000000000009")])  # fmt: skip
    write_jsonl_gz(root / "pairs" / "cross.jsonl.gz", [{"damage": _damage("0101")}])
    return root


def test_build_joins_previous_and_current_photographs_to_panel_keys(tmp_path: Path) -> None:
    root = _root(tmp_path)
    out = tmp_path / "out"
    main(["build", "--root", str(root), "--out", str(out)])
    (key,) = read_jsonl_gz(out / "keys.jsonl.gz")
    assert key["damage"] == _damage("0101") and key["in_v1"]
    assert (key["g0"], key["g1"], key["role"], key["unit"]) == ("c", "d", "fit", "u1")
    ids = [p["id"] for p in key["previous"]]
    assert ids == sorted(f"prev:{previous_hash(SALT, BID, n)}" for n in ("a.jpg", "b.jpg"))
    assert key["previous"][0]["shot"] == "20190601" and key["previous"][0]["grade"] == "c"
    assert key["current"] == [{"id": "cur:r1", "shot": "20240601"}]  # 写真区分 1 is not current
    photos = [
        json.loads(x) for x in (out / "previous_photos.jsonl").read_text("utf-8").splitlines()
    ]
    sources = sorted(p["source"] for p in photos)
    assert sources == [f"{FOLDER}/prev_photos/a.jpg", f"{FOLDER}/prev_photos/b.jpg"]
    counts = json.loads((out / "counts.json").read_text(encoding="utf-8"))
    assert counts["tbl_prev_photos_rows"] == 7  # noqa: PLR2004
    assert counts["tbl_prev_photos_no_file_or_key"] == 1
    assert counts["tbl_prev_photos_not_in_panel"] == 2  # noqa: PLR2004 - 0909, and 0102's low coverage
    assert counts["tbl_prev_photos_bridge_folder_unknown"] == 1
    assert counts["keys_fit_with_current"] == 1 and counts["previous_photos_on_v1_damages"] == 2  # noqa: PLR2004


def test_embed_rows_and_staging_on_miyabi(tmp_path: Path) -> None:
    root = _root(tmp_path)
    out = tmp_path / "v1m" / "pairs_v2"
    main(["build", "--root", str(root), "--out", str(out)])
    rows = {json.loads(x)["id"]: json.loads(x)["images"][0]
            for x in (out / "photos.jsonl").read_text("utf-8").splitlines()}  # fmt: skip
    ha, hb = previous_hash(SALT, BID, "a.jpg"), previous_hash(SALT, BID, "b.jpg")
    assert rows["cur:r1"] == "../train/images/ab/abcd1234.jpg"
    assert rows[f"prev:{ha}"] == f"../pairs_v2_previous/images/{ha[:2]}/{ha}.jpg"
    # Miyabi: a.jpg came from the Mac with an NFD folder name and an upper-case name; b.jpg is a
    # pairs v1 photograph already cached; the current photograph is in its split
    src = tmp_path / "src"
    folder = unicodedata.normalize("NFD", FOLDER)
    (src / folder / "prev_photos").mkdir(parents=True)
    (src / folder / "prev_photos" / "A.JPG").write_bytes(b"a")
    v1 = tmp_path / "v1m" / "pairs_previous" / "images"
    (v1 / hb[:2]).mkdir(parents=True)
    (v1 / hb[:2] / f"{hb}.jpg").write_bytes(b"b")
    (tmp_path / "v1m" / "train" / "images" / "ab").mkdir(parents=True)
    (tmp_path / "v1m" / "train" / "images" / "ab" / "abcd1234.jpg").write_bytes(b"c")
    dest = tmp_path / "v1m" / "pairs_v2_previous"
    main(["stage", "--out", str(out), "--src", str(src), "--v1-images", str(v1),
          "--dest", str(dest)])  # fmt: skip
    staged = json.loads((out / "staged.json").read_text(encoding="utf-8"))
    assert (staged["from_src"], staged["from_v1"], staged["rows_found"]) == (1, 1, 3)
    assert (dest / "images" / ha[:2] / f"{ha}.jpg").read_bytes() == b"a"
    main(["stage", "--out", str(out), "--src", str(src), "--v1-images", str(v1),
          "--dest", str(dest)])  # fmt: skip
    assert json.loads((out / "staged.json").read_text(encoding="utf-8"))["present"] == 2  # noqa: PLR2004
