"""S8's consequence: repeated measured values against the change the photographs show."""

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from cgm_ml.eval.audit import Rater, half
from cgm_ml.eval.inherit_photos import analyse, contrasts, main, value_group

GRADES = ("a", "b", "c", "d", "e")


def _state(grade: str, measured: str | None, unit: str | None = "mm") -> dict[str, Any]:
    return {"grade": grade, "factor_a": None, "factor_b": None, "measured": measured,
            "unit": unit, "source": "row"}  # fmt: skip


def _key(damage: str, unit: str, g0: str, g1: str, v0: str | None, v1: str | None,
         role: str = "confirm") -> dict[str, Any]:  # fmt: skip
    return {"damage": damage, "bridge": f"B{unit}", "unit": unit, "role": role, "office": "01",
            "damage_type": "ひびわれ", "damage_code": "06", "key_coverage": 1.0,
            "previous": _state(g0, v0), "current": _state(g1, v1)}  # fmt: skip


def test_value_groups() -> None:
    assert value_group(_key("d", "u", "c", "c", "0.2", "0.20")) == "repeat"
    assert value_group(_key("d", "u", "c", "c", "W=0.2/L=500", "W=0.3/L=500")) == "other"
    assert value_group(_key("d", "u", "c", "c", "0.2", "0.4")) == "larger"
    assert value_group(_key("d", "u", "c", "c", "0.4", "0.2")) == "smaller"
    assert value_group(_key("d", "u", "c", "d", "0.2", "0.2")) == "recorded_worse"
    assert value_group(_key("d", "u", "d", "c", "0.2", "0.2")) is None  # recorded better
    assert value_group(_key("d", "u", "c", "c", None, "0.2")) is None
    assert value_group(_key("d", "u", "NA", "c", "0.2", "0.2")) is None


def test_contrasts_tell_hidden_growth_from_stability() -> None:
    rng = np.random.default_rng(0)
    units = [f"u{i % 40}" for i in range(800)]
    groups = np.array(["repeat"] * 400 + ["larger"] * 400)
    grows = np.r_[rng.normal(0.25, 0.1, 400), rng.normal(0.25, 0.1, 400)]  # repeats hide growth
    still = np.r_[rng.normal(0.0, 0.1, 400), rng.normal(0.25, 0.1, 400)]  # repeats are stable
    hidden = contrasts(groups, grows, units, floor=0.15, n_boot=50)
    stable = contrasts(groups, still, units, floor=0.15, n_boot=50)
    assert abs(hidden["repeat_minus_larger"]["estimate"]) < 0.1  # noqa: PLR2004
    assert 0.4 < hidden["auroc_larger_vs_repeat"]["estimate"] < 0.6  # noqa: PLR2004
    assert stable["repeat_minus_larger"]["high"] < -0.5  # noqa: PLR2004
    assert stable["auroc_larger_vs_repeat"]["estimate"] > 0.9  # noqa: PLR2004
    assert stable["groups"]["repeat"]["damages"] == 400  # noqa: PLR2004


def _answer(degree: str) -> str:
    return json.dumps({"finding": "主桁にひびわれが見られる。", "damage_type": "ひびわれ",
                       "degree": degree, "secondary": []}, ensure_ascii=False)  # fmt: skip


def _world(n: int = 240) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
                                  list[dict[str, Any]], dict[str, str]]:  # fmt: skip
    """Repeats and larger values; photographs of larger values look one grade worse."""
    panel, cross, within, answers = [], [], [], {}
    for i in range(n):
        unit, kind = f"u{i % 24}", ("repeat", "larger")[i % 2]
        v1 = "0.2" if kind == "repeat" else "0.4"
        panel.append(_key(f"d{i}", unit, "c", "c", "0.2", v1))
        cross.append({"damage": f"d{i}", "unit": unit, "role": "confirm", "office": "01",
                      "damage_type": "ひびわれ", "previous": [{"image_hash": f"p{i}"}],
                      "current": [{"record_id": f"c{i}"}]})  # fmt: skip
        answers[f"prev:p{i}"] = _answer("c")
        answers[f"cur:c{i}"] = _answer("c" if kind == "repeat" else "d")
        within.append({"unit": unit, "role": "confirm", "damage_type": "ひびわれ",
                       "current": [{"record_id": f"w{i}a"}, {"record_id": f"w{i}b"}]})  # fmt: skip
        answers[f"cur:w{i}a"] = answers[f"cur:w{i}b"] = _answer("c")
    return panel, cross, within, answers


def test_analyse_reads_each_rater_and_their_mean() -> None:
    panel, cross, within, answers = _world()
    raters = {"E7": Rater(answers, {}), "E14": Rater(answers, {})}
    report = analyse(panel, cross, within, raters, n_boot=20)
    assert report["groups"] == {"repeat": 120, "larger": 120}
    assert set(report["raters"]) == {"E7", "E14", "mean"}
    mean = report["raters"]["mean"]
    assert mean["auroc_larger_vs_repeat"]["estimate"] == 1.0
    assert mean["groups"]["repeat"]["looks_worse"]["estimate"] == 0.0


def _gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def test_cli_uses_one_half_of_the_confirm_units(tmp_path: Path) -> None:
    panel, cross, within, answers = _world()
    panel.append(_key("f1", "u0", "c", "c", "0.2", "0.2", role="fit"))
    root = tmp_path / "v1"
    (root / "eval").mkdir(parents=True)
    (root / "SALT").write_text("salt\n", encoding="utf-8")
    _gz(root / "panel" / "elements.jsonl.gz", panel)
    _gz(root / "pairs" / "cross.jsonl.gz", cross)
    _gz(root / "pairs" / "within.jsonl.gz", within)
    lines = [json.dumps({"id": k.removeprefix("cur:"), "completions": [v]}, ensure_ascii=False)
             for k, v in answers.items()]  # fmt: skip
    (root / "eval" / "out.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = tmp_path / "audit.yaml"
    config.write_text("root: v1\nraters:\n  E7:\n    greedy:\n      - eval/out.jsonl\n",
                      encoding="utf-8")  # fmt: skip
    out = tmp_path / "out"
    main(["--config", str(config), "--out", str(out), "--n-boot", "10"])
    report = json.loads((out / "photos.json").read_text(encoding="utf-8"))
    in_a = sum(half(f"u{u}", "salt") == "A" for u in range(24))
    assert report["half"] == "A" and report["cross_damages"] == in_a * 10
    assert 0 < report["keys_with_values_and_photos"] == report["panel_keys"]
