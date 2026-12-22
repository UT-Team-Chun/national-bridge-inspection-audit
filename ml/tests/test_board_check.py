import json
from pathlib import Path

import numpy as np

from cgm_ml.eval.audit import Rater
from cgm_ml.eval.board_check import pair_flags, quantities, read_detections


def _write(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )


def test_board_detections_and_flags(tmp_path: Path) -> None:
    cur, prev = tmp_path / "cur.jsonl", tmp_path / "prev.jsonl"
    _write(cur, [{"id": "r1", "completions": ['{"blackboard": true, "text": "腐食 程度 d"}']},
                 {"id": "r2", "completions": ['{"blackboard": false, "text": ""}']}])  # fmt: skip
    _write(prev, [{"id": "prev:h1", "completions": ['{"blackboard": true, "text": "P1-G2"}']},
                  {"id": "prev:h2", "completions": ["not json"]}])  # fmt: skip
    labels = read_detections([cur, prev])
    assert labels["cur:r1"] == {"board": True, "answer": True, "parsed": True}
    assert labels["prev:h1"]["board"] and not labels["prev:h1"]["answer"]
    assert labels["prev:h2"]["parsed"] is False
    cross = [
        {"previous": [{"image_hash": "h1"}], "current": [{"record_id": "r2"}]},
        {"previous": [{"image_hash": "h2"}], "current": [{"record_id": "r1"}]},
        {"previous": [{"image_hash": "h9"}], "current": [{"record_id": "r2"}]},
    ]
    flags, missing = pair_flags(cross, labels, ("board", "answer"))
    assert flags["board"].tolist() == [True, True, False]
    assert flags["answer"].tolist() == [False, True, False]
    assert missing == 1


def test_marks_detections_flag_numbers_and_any(tmp_path: Path) -> None:
    cur = tmp_path / "cur.jsonl"
    _write(cur, [
        {"id": "r1", "completions": ['{"blackboard": false, "marks": true, "crack_scale": false, "text": "0.2"}']},
        {"id": "r2", "completions": ['{"blackboard": false, "marks": false, "crack_scale": true, "text": ""}']},
        {"id": "prev:h1", "completions": ['{"blackboard": false, "marks": false, "crack_scale": false, "text": ""}']},
    ])  # fmt: skip
    labels = read_detections([cur], "marks")
    cross = [{"previous": [{"image_hash": "h1"}], "current": [{"record_id": "r1"}]},
             {"previous": [{"image_hash": "h1"}], "current": [{"record_id": "r2"}]}]  # fmt: skip
    flags, missing = pair_flags(cross, labels, ("any", "number", "answer"))
    assert flags["any"].tolist() == [True, True]
    assert flags["number"].tolist() == [True, False]
    assert not flags["answer"].any()
    assert missing == 0


def _answer(degree: str) -> str:
    return json.dumps({"finding": "ひびわれ", "damage_type": "ひびわれ", "degree": degree, "secondary": []},
                      ensure_ascii=False)  # fmt: skip


def test_quantities_drop_flagged_pairs() -> None:
    rows, greedy = [], {}
    for i in range(16):
        change = "worse" if i < 8 else "same"
        rows.append({"damage_type": "ひびわれ", "change": change, "unit": f"u{i % 4}", "area": "x",
                     "previous": [{"image_hash": f"h{i}"}], "current": [{"record_id": f"r{i}"}]})  # fmt: skip
        greedy[f"prev:h{i}"] = _answer("b")
        greedy[f"cur:r{i}"] = _answer("d" if change == "worse" else "b")
    flagged = np.array([i % 2 == 0 for i in range(16)])
    q = quantities(rows, Rater(greedy=greedy, samples={}), {"any": flagged}, n_boot=20)
    assert q["all"]["pairs"] == 16 and q["without_any"]["pairs"] == 8
    assert q["without_any"]["cracking"]["estimate"] == 1.0
    assert q["flagged_share"]["worse"]["any"] == 0.5
    assert q["flagged_share_by_type"]["cracking"]["pairs"] == 16
