"""Measured crack widths against the rater's visible change."""

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.eval.audit import Rater
from cgm_ml.eval.measured_check import main, quantities, read_widths, width


def test_width_is_the_first_number_in_mm_up_to_5() -> None:
    assert width("0.2", "mm") == 0.2
    assert width("0.3", "㎜") == 0.3
    assert width("W=0.2", "mm") == 0.2
    assert width("幅0.25", "mm") == 0.25
    assert width("0.2/500", "mm/mm") == 0.2
    assert width("0.2(L=1200)", "mm") == 0.2
    assert width("w=0.1,間隔0.5m以上", "mm") == 0.1
    assert width("0.2×1.5", "mm×m") == 0.2
    assert width("0.2-1.5", "mm-m") == 0.2
    assert width("500/0.2", "mm/mm") is None
    assert width("1.5", "m") is None
    assert width("0.2", "") is None
    assert width("なし", "mm") is None


def test_read_widths_keeps_keys_with_a_width_in_both_cycles(tmp_path: Path) -> None:
    rows = [{"damage": "d1", "previous": {"measured": "0.2", "unit": "mm"},
             "current": {"measured": "0.3", "unit": "mm"}},
            {"damage": "d2", "previous": {"measured": "0.2", "unit": "mm"}, "current": None},
            {"damage": "d3", "previous": {"measured": "0.1", "unit": "mm"},
             "current": {"measured": "0.1", "unit": "mm"}}]  # fmt: skip
    path = tmp_path / "elements.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    assert read_widths(path, {"d1", "d2"}) == {"d1": (0.2, 0.3)}


def _answer(degree: str) -> str:
    return json.dumps({"finding": "ひびわれ", "damage_type": "ひびわれ", "degree": degree,
                       "secondary": []}, ensure_ascii=False)  # fmt: skip


def _pair(i: int, change: str, w0: float, w1: float) -> tuple[dict[str, Any], tuple[float, float]]:
    row = {"damage": f"d{i}", "damage_type": "ひびわれ", "change": change, "g0": "b",
           "unit": f"u{i % 4}", "area": None, "previous": [{"image_hash": f"p{i}"}],
           "current": [{"record_id": f"c{i}"}]}  # fmt: skip
    return row, (w0, w1)


def test_quantities_compare_wider_with_the_same_number() -> None:
    made = [_pair(i, "same", 0.2, 0.3) for i in range(6)] + [
        _pair(i, "same", 0.2, 0.2) for i in range(6, 12)
    ]
    rows = [r for r, _ in made]
    widths = {r["damage"]: w for r, w in made}
    # visible severity from the greedy answer's grade letter: wider damages look worse now
    greedy = {}
    for r, (w0, w1) in made:
        greedy[f"prev:{r['previous'][0]['image_hash']}"] = _answer("b")
        greedy[f"cur:{r['current'][0]['record_id']}"] = _answer("d" if w1 > w0 else "b")
    rater = Rater(greedy=greedy, samples={})
    q = quantities(rows, rater, widths, n_boot=50)
    assert q["pairs"] == 12
    assert q["counts"] == {"same|same": 6, "same|wider": 6}
    assert q["wider_vs_same"]["estimate"] == pytest.approx(1.0)
    assert q["wider_vs_same_recorded_unchanged"]["positive"] == 6
    assert q["narrower_vs_same_recorded_unchanged"]["positive"] == 0
    assert q["spearman"]["estimate"] > 0.9


def test_main_reports_the_pairs_without_marks(tmp_path: Path) -> None:
    made = [_pair(i, "same", 0.2, 0.3) for i in range(6)] + [
        _pair(i, "same", 0.2, 0.2) for i in range(6, 12)
    ]
    root = tmp_path / "root"
    (root / "pairs").mkdir(parents=True)
    rows = [{**r, "role": "confirm"} for r, _ in made]
    with gzip.open(root / "pairs" / "cross.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    panel = tmp_path / "elements.jsonl.gz"
    with gzip.open(panel, "wt", encoding="utf-8") as f:
        for r, (w0, w1) in made:
            f.write(json.dumps({"damage": r["damage"],
                                "previous": {"measured": str(w0), "unit": "mm"},
                                "current": {"measured": str(w1), "unit": "mm"}}) + "\n")  # fmt: skip
    greedy, marks = [], []
    for r, (w0, w1) in made:
        greedy.append(
            {"id": f"prev:{r['previous'][0]['image_hash']}", "completions": [_answer("b")]}
        )
        greedy.append({"id": r["current"][0]["record_id"],
                       "completions": [_answer("d" if w1 > w0 else "b")]})  # fmt: skip
        written = r["damage"] in ("d0", "d1", "d6")
        reply = {"blackboard": False, "marks": written, "crack_scale": False,
                 "text": "0.3" if written else ""}  # fmt: skip
        marks.append({"id": r["current"][0]["record_id"],
                      "completions": [json.dumps(reply)]})  # fmt: skip
    (root / "eval").mkdir()
    (root / "eval" / "g.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in greedy) + "\n", encoding="utf-8"
    )
    (tmp_path / "marks.jsonl").write_text(
        "\n".join(json.dumps(x) for x in marks) + "\n", encoding="utf-8"
    )
    config = tmp_path / "audit.yaml"
    config.write_text(
        "root: root\nraters:\n  E7:\n    greedy:\n      - eval/g.jsonl\n", encoding="utf-8"
    )
    out = tmp_path / "out.json"
    main(["--config", str(config), "--panel", str(panel), "--half", "all",
          "--marks", str(tmp_path / "marks.jsonl"), "--n-boot", "20", "--out", str(out)])  # fmt: skip
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["marks"]["cracking_pairs_flagged"] == {"any": 3, "number": 3}
    q = report["raters"]["E7"]
    assert q["pairs"] == 12 and q["without_any"]["pairs"] == 9
    assert q["without_number"]["wider_vs_same"]["positive"] == 4
