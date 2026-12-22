"""Registry bridges' offices and areas for the national S1 units (synthetic cache and deposits)."""

import gzip
import json
import urllib.parse
from pathlib import Path

import pytest

from cgm_ml.datasets.xroad_offices import main, places

A, B, C = "35.00000,139.00000", "35.00100,139.00100", "36.00000,140.00000"


def _form0(cache: Path, fid: str, office: str, name: str = "") -> None:
    folder = cache / "report/2019" / urllib.parse.quote(fid, safe="")
    folder.mkdir(parents=True)
    info = {"office_value": office, "bridge_name": name}
    (folder / "0.json").write_text(json.dumps({"result": [{"basicinfo": info}]}))


def _registry(path: Path, rows: list[tuple[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(
            json.dumps({"bridge": b, "area": a, "key": i}) + "\n" for i, (b, a) in enumerate(rows)
        )
    return path


def test_offices_from_form0_and_areas_from_every_deposit(tmp_path: Path) -> None:
    _form0(tmp_path / "cache", A, " x国道事務所 ", "a橋(上り)")
    _form0(tmp_path / "cache", B, "x国道事務所")
    v0 = _registry(tmp_path / "v0.jsonl.gz", [(A, "東北"), (A, "東北"), (B, "東北")])
    v1 = _registry(tmp_path / "v1.jsonl.gz", [(B, "東北"), (C, "近畿")])
    table, conflicts = places(tmp_path / "cache", [v0, v1])
    assert conflicts == 0
    assert table == {A: {"office": "x国道事務所", "name": "a橋(上り)", "area": "東北"},
                     B: {"office": "x国道事務所", "name": None, "area": "東北"},
                     C: {"office": None, "name": None, "area": "近畿"}}  # fmt: skip
    main(["--cache", str(tmp_path / "cache"), "--registries", str(v0), str(v1),
          "--out", str(tmp_path / "out/offices.json")])  # fmt: skip
    assert json.loads((tmp_path / "out/offices.json").read_text()) == table


def test_a_bridge_under_two_areas_stops(tmp_path: Path) -> None:
    v0 = _registry(tmp_path / "v0.jsonl.gz", [(A, "東北")])
    v1 = _registry(tmp_path / "v1.jsonl.gz", [(A, "近畿")])
    with pytest.raises(SystemExit):
        main(["--cache", str(tmp_path), "--registries", str(v0), str(v1),
              "--out", str(tmp_path / "offices.json")])  # fmt: skip
