import json

import numpy as np
import pytest
from PIL import Image

from cgm_ml.eval import resolution_check as rc


def _pair(rid: str, damage_type: str) -> dict[str, object]:
    return {"damage_type": damage_type, "bridge": f"b{rid}", "current": [{"record_id": rid}]}


def test_choose_takes_the_most_common_types_in_salted_order(monkeypatch) -> None:
    monkeypatch.setattr(rc, "N_TYPES", 2)
    monkeypatch.setattr(rc, "PER_TYPE", 3)
    cross = [_pair(f"a{k}", "腐食") for k in range(5)] + [
        _pair(f"c{k}", "ひびわれ") for k in range(4)
    ]
    cross += [_pair("z0", "うき")]
    chosen = rc.choose(cross)
    assert [r["damage_type"] for _, r in chosen].count("腐食") == 3
    assert [r["damage_type"] for _, r in chosen].count("ひびわれ") == 3
    assert "z0" not in {rid for rid, _ in chosen}
    corrosion = [rid for rid, r in chosen if r["damage_type"] == "腐食"]
    assert corrosion == sorted(corrosion, key=rc._order)


def test_mean_interval_brackets_the_mean() -> None:
    values = np.array([0.1, 0.2, 0.3, 0.4, -0.1, 0.0])
    out = rc._mean_interval(values, ["a", "a", "b", "b", "c", "c"])
    assert out["mean"] == pytest.approx(values.mean())
    assert out["low"] <= out["mean"] <= out["high"]


def test_build_writes_four_versions_of_each_photograph(tmp_path, monkeypatch) -> None:
    export = tmp_path / "export/current"
    (export / "images/ab").mkdir(parents=True)
    Image.new("RGB", (1280, 960), (120, 80, 40)).save(export / "images/ab/ab1.jpg", "JPEG")
    (export / "rows.jsonl").write_text(
        '{"id": "cur:ab1", "images": ["images/ab/ab1.jpg"], "messages": [], "meta": {}}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(rc, "EXPORT", export)
    monkeypatch.setattr(rc, "OUT", tmp_path / "out")
    monkeypatch.setattr(rc, "read_jsonl_gz", lambda _p: [_pair("ab1", "腐食")])
    summary = rc.build()
    assert summary["photographs"] == 1
    sizes = {}
    for version, _ in rc.VERSIONS:
        with Image.open(tmp_path / f"out/images/{version}/ab/ab1.jpg") as im:
            sizes[version] = max(im.size)
    assert sizes == {"orig": 1280, "r1280": 1280, "r960": 960, "r640": 640}


def _answer(degree: str) -> str:
    return json.dumps({"finding": "腐食がある。", "damage_type": "腐食", "degree": degree,
                       "secondary": []}, ensure_ascii=False)  # fmt: skip


def test_analyse_compares_each_version_with_the_export_and_reads_what_arrived(
    tmp_path, monkeypatch
) -> None:
    out = tmp_path / "out"
    rows, outputs = [], []
    for rid, bridge in (("aa1", "b1"), ("aa2", "b2"), ("aa3", "b3")):
        for version, _ in rc.VERSIONS:
            rows.append({"id": f"{version}:{rid}", "images": [], "messages": [],
                         "meta": {"version": version, "damage_type": "腐食", "bridge": bridge}})  # fmt: skip
            degree = "d" if version == "r640" else "c"
            outputs.append({"id": f"{version}:{rid}", "completions": [_answer(degree)]})
    out.mkdir()
    (out / "rows_all.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    (out / "eval/rescheck-e7").mkdir(parents=True)
    (out / "eval/rescheck-e7/outputs.jsonl").write_text(
        "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outputs)
    )
    monkeypatch.setattr(rc, "OUT", out)
    report = rc.analyse()
    e7 = report["raters"]["E7"]
    assert report["files_read"]["E7"] == {
        "greedy": ["eval/rescheck-e7/outputs.jsonl"],
        "samples": [],
    }
    assert "E14" not in report["raters"]
    assert e7["r1280"]["minus_orig"]["mean"] == pytest.approx(0.0)
    assert e7["r640"]["minus_orig"]["mean"] > 0
    assert e7["r1280"]["same_greedy_answer"] == 1.0
    assert e7["r640"]["same_greedy_answer"] == 0.0
