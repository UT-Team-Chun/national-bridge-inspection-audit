"""The multi-view model's evaluation (plan P1, S4) on a world whose answers are known."""

import json
from typing import Any

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from cgm_ml.eval.multiview import combine, damages, evaluate, summary
from cgm_ml.eval.score import score_rows


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": damage_type,
                       "degree": degree, "secondary": []}, ensure_ascii=False)  # fmt: skip


def _world(
    n: int = 300,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """Corrosion d on every damage. Photograph A shows it (answered d), photograph B is a distant view
    (answered b) on half the damages; with both photographs the model answers d on all of them."""
    pmv, pm, joint, single = [], [], {}, {}
    for i in range(n):
        gold = gold_to_json(GoldRecord(damage_type="腐食", degree="d"))
        a, b = f"r{i}a", f"r{i}b"
        meta = {"cluster": f"u{i % 30}", "split": ("test_id", "test_temporal", "val")[i % 3]}
        pmv.append(
            {"id": f"mv:d{i}", "setting": "PMV", "gold": gold, "meta": {**meta, "records": [a, b]}}
        )
        pm += [{"id": a, "setting": "PM", "gold": gold, "meta": meta},
               {"id": b, "setting": "PM", "gold": gold, "meta": meta}]  # fmt: skip
        joint[f"mv:d{i}"] = _answer("腐食", "d")
        single[a] = _answer("腐食", "d")
        single[b] = _answer("腐食", "b") if i % 2 else _answer("腐食", "d")
    return pmv, pm, joint, single


def test_both_photographs_beat_one_at_a_time() -> None:
    pmv, pm, joint, single = _world()
    j = {r.id: r for r in score_rows(pmv, joint)}
    s = {r.id: r for r in score_rows(pm, single)}
    d = damages(pmv, j, s)
    report = evaluate(d, d, n_boot=200, n_boot_described=50)
    t = report["tests"]
    assert t["H1"]["joint"] == 1.0 and t["H1"]["single"] == 0.75
    assert t["H1"]["estimate"] == 0.25 and t["H1"]["supported"]
    assert t["H2"]["estimate"] == 0.0 and not t["H2"]["supported"]  # the type was always right
    assert report["against_rules"]["severe"]["grade"]["estimate"] == 0.0  # max grade recovers d
    assert report["against_rules"]["agree"]["grade"]["estimate"] == 0.0  # A always shows it here
    assert report["by_agreement"]["disagree"]["damages"] == 150
    assert report["by_agreement"]["agree"]["grade"]["estimate"] == 0.0
    assert report["safety"]["undercall_single"]["estimate"] == 0.25  # b for a severe d
    assert report["safety"]["undercall_joint"]["estimate"] == 0.0
    assert set(report["by_group"]) == {"ID", "temporal"}  # val belongs to ID
    assert "| H1 grade | 100.0 | 75.0 | +25.0" in summary(report)


def test_combining_rules() -> None:
    pmv, pm, joint, single = _world(4)
    s = {r.id: r for r in score_rows(pm, single)}
    j = {r.id: r for r in score_rows(pmv, joint)}
    d = damages(pmv, j, s)
    severe = combine(d.second, d.first, "severe")  # the more severe of the two, whichever is first
    assert all(r.grade == 3 for r in severe)
    assert combine(d.second, d.first, "agree") == list(d.second)
