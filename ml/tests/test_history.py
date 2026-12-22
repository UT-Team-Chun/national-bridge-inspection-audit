"""The history model's evaluation (plan P1, S3) on a synthetic world whose answers are known."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alg.core.inspection_record.schema import Progression, Setting
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.audit import Rater
from cgm_ml.eval.history import (
    MARGIN,
    Photos,
    Run,
    change_score,
    damages,
    evaluate,
    read_answer,
    read_rows,
    run_config,
    summary,
)

GRADES = ("a", "b", "c", "d", "e")
UNITS = 40


def _answer(degree: str, progression: str | None = None, damage_type: str = "腐食") -> str:
    out: dict[str, Any] = {"finding": "主桁に腐食が見られる。", "damage_type": damage_type,
                           "degree": degree, "secondary": []}  # fmt: skip
    if progression is not None:
        out["progression"] = progression
    return json.dumps(out, ensure_ascii=False)


def test_answers_are_read_end_to_end() -> None:
    assert read_answer(_answer("d"), Setting.PM).degree == "d"
    assert read_answer(_answer("a", damage_type="損傷なし"), Setting.PM).degree == "a"
    unreadable = read_answer("not json", Setting.PM)
    assert (unreadable.degree, unreadable.damage_type) == ("a", None)
    assert (
        read_answer(_answer("d", "progressed"), Setting.PMRP).progression is Progression.PROGRESSED
    )
    # the joint score: progression signs averaged over the answers that give one
    texts = [_answer("d", "progressed"), _answer("c", "no_change"), "x", _answer("a", "repaired")]
    assert change_score(texts) == 0.0
    assert change_score([_answer("d", "new"), _answer("d", "progressed")]) == 1.0
    assert np.isnan(change_score(["x"]))


def _world(n: int = 600, seed: int = 0) -> dict[str, Any]:
    """Damages with one previous and one current photograph each: a tenth recorded worse (c -> d),
    a tenth better (c -> a), the rest unchanged (c). HIST anchors on the record in PMR, reads the
    current degree in PMRP, judges the change without error in PMRP-R and reads each photograph
    alone with noise in PM."""
    rng = np.random.default_rng(seed)
    rows, cross = [], []
    out: dict[str, dict[str, Any]] = {k: {} for k in ("PM", "PMR", "PMRP", "PMRP-R", "previous")}
    samples: dict[str, dict[str, list[str]]] = {"PM": {}, "PMRP-R": {}, "previous": {}}
    for i in range(n):
        change = "worse" if i % 10 == 0 else ("better" if i % 10 == 1 else "same")
        g1 = {"worse": "d", "better": "a", "same": "c"}[change]
        progression = {"worse": "progressed", "better": "repaired", "same": "no_change"}[change]
        unit, rid, prev = f"u{i % UNITS}", f"c{i}", f"p{i}"
        gold = GoldRecord(damage_type="腐食" if g1 != "a" else "損傷なし", degree=g1,
                          progression=Progression(progression))  # fmt: skip
        rows.append({"id": rid, "images": [f"prev/{prev}.jpg", f"cur/{rid}.jpg"],
                     "gold": gold_to_json(gold),
                     "meta": {"cluster": unit, "change": change, "previous_degree": "c",
                              "split": ("test_id", "test_temporal", "test_ood_office")[i % 3],
                              "damage": f"d{i}"}})  # fmt: skip
        cross.append({"damage": f"d{i}", "unit": unit, "damage_type": "腐食", "change": change,
                      "progression": progression, "role": "confirm",
                      "previous": [{"image_hash": prev}], "current": [{"record_id": rid}]})  # fmt: skip
        out["PMR"][rid] = _answer("c", "no_change")
        out["PMRP"][rid] = _answer(g1, progression)
        out["PMRP-R"][rid] = _answer(g1, progression)
        samples["PMRP-R"][rid] = [_answer(g1, progression)] * 8

        def noisy(level: int) -> list[str]:
            return [_answer(GRADES[int(np.clip(round(level + rng.normal(0, 1.2)), 0, 4))])
                    for _ in range(9)]  # fmt: skip

        now, before = noisy(GRADES.index(g1)), noisy(2)
        out["PM"][rid], samples["PM"][rid] = now[0], now[1:]
        out["previous"][f"prev:{prev}"], samples["previous"][f"prev:{prev}"] = (
            before[0],
            before[1:],
        )
    return {"rows": rows, "cross": cross, "greedy": out, "samples": samples}


def _evaluate(world: dict[str, Any], n_boot: int = 200) -> dict[str, Any]:
    rows = {r["id"]: r for r in world["rows"]}
    photos = Photos.from_rows(rows)
    g = world["greedy"]
    settings = {"PM": Setting.PM, "PMR": Setting.PMR, "PMRP": Setting.PMRP, "PMRP-R": Setting.PMRP}
    runs = {"HIST": {k: Run.from_outputs(photos, g[k], s) for k, s in settings.items()},
            "Q35": {k: Run.from_outputs(photos, g[k], settings[k]) for k in ("PM", "PMR")}}  # fmt: skip
    s = world["samples"]
    pm = Rater({**{f"cur:{k}": v for k, v in g["PM"].items()}, **g["previous"]},
               {**{f"cur:{k}": v for k, v in s["PM"].items()}, **s["previous"]})  # fmt: skip
    joint = {k: [v, *s["PMRP-R"][k]] for k, v in g["PMRP-R"].items()}
    groups = dict(zip(photos.ids, photos.group.tolist(), strict=True))
    dmg, left_out = damages(world["cross"], joint, pm, groups)
    assert left_out == 0
    return evaluate(photos, runs, dmg, n_boot=n_boot, n_boot_described=50)


def test_the_registered_tests_see_what_the_world_holds() -> None:
    report = _evaluate(_world())
    t = report["tests"]
    assert t["H1"]["estimate"] == 1.0 and t["H1"]["p_above"] == 0.0 and t["H1"]["supported"]
    assert t["H2"]["estimate"] == 0.0 and t["H2"]["non_inferior"]
    assert t["H3"]["estimate"] > 0.1 and t["H3"]["supported"]  # joint 1.0, PCC below it
    joint = report["change_scores"]["all"]["worsening"]["joint"]["estimate"]
    assert joint == 1.0
    acc = report["accuracy"]
    assert acc["HIST PMR"]["anchoring"]["worse"] == 1.0  # it gives the previous degree
    assert acc["HIST PMRP"]["anchoring"]["worse"] == 0.0
    copy = acc["copy previous"]["degree"]
    assert (copy["same"]["estimate"], copy["worse"]["estimate"]) == (1.0, 0.0)
    assert report["paired"]["HIST PMRP - HIST PMR"]["better"]["estimate"] == 1.0
    assert set(report["by_group"]) == {"ID", "temporal", "OOD"}
    assert "腐食" in report["change_scores"]["by_type"]
    assert "| H1 PMRP - PMR, worse (pt) | +100.0" in summary(report)


def test_h2_fails_when_unchanged_records_are_lost() -> None:
    world = _world()
    for r in world["rows"]:  # PMRP now calls a sixth of the unchanged damages worse
        if r["meta"]["change"] == "same" and int(r["id"][1:]) % 6 == 2:
            world["greedy"]["PMRP"][r["id"]] = _answer("d", "progressed")
    t = _evaluate(world)["tests"]
    assert t["H2"]["estimate"] < -MARGIN and not t["H2"]["non_inferior"]


def test_missing_and_unreadable_answers_count_as_a() -> None:
    world = _world(n=60)
    rows = {r["id"]: r for r in world["rows"]}
    photos = Photos.from_rows(rows)
    outputs = dict(world["greedy"]["PMR"])
    del outputs["c0"]
    outputs["c2"] = "{broken"
    run = Run.from_outputs(photos, outputs, Setting.PMR)
    assert (run.missing, run.unreadable) == (1, 2)
    assert run.degree[photos.ids.index("c0")] == "a"


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")  # fmt: skip


def test_run_config_reads_the_files_and_checks_the_rows(tmp_path: Path) -> None:
    world = _world(n=200)
    root = tmp_path / "v1"
    write_jsonl_gz(root / "pairs" / "cross.jsonl.gz", world["cross"])
    rows = world["rows"]
    files = {"PM": "rows_pm.jsonl", "PMR": "rows_pmr.jsonl", "PMRP": "rows.jsonl",
             "PMRP-R": "rows_norec.jsonl"}  # fmt: skip
    for name in files.values():  # one photograph listed twice under its damage counts once
        _write(root / "export" / "pairs_history" / name, [*rows, rows[5]])
    systems: dict[str, Any] = {"HIST": {}, "Q35": {}}
    for k in ("PM", "PMR", "PMRP", "PMRP-R", "previous"):
        greedy = [{"id": i, "completions": [t]} for i, t in world["greedy"][k].items()]
        _write(root / "eval" / f"hist-{k}" / "outputs.jsonl", greedy)
        systems["HIST"][k] = {"greedy": f"eval/hist-{k}/outputs.jsonl"}
        if k in world["samples"]:
            n8 = [{"id": i, "completions": t} for i, t in world["samples"][k].items()]
            _write(root / "eval" / f"hist-{k}-n8" / "outputs.jsonl", n8)
            systems["HIST"][k]["samples"] = f"eval/hist-{k}-n8/outputs.jsonl"
    for k in ("PM", "PMR"):
        systems["Q35"][k] = systems["HIST"][k]
    config = {"root": "v1", "rows": {k: f"export/pairs_history/{v}" for k, v in files.items()},
              "systems": systems}  # fmt: skip
    report = run_config(config, tmp_path, n_boot=50, n_boot_described=20)
    assert report["photos"] == 200 and report["change_scores"]["left_out"] == 0
    assert report["tests"]["H1"]["estimate"] == 1.0
    _write(root / "export" / "pairs_history" / files["PMR"], rows[::-1])
    with pytest.raises(SystemExit, match="PMR rows"):
        run_config(config, tmp_path, n_boot=50, n_boot_described=20)
    assert len(read_rows(root / "export" / "pairs_history" / files["PM"])) == 200
