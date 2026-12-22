"""Table 1 of the flagship, the FY2025 cohort's rows: the four pre-registered questions.

    python3 scripts/table_confirm.py   # from docs/paper/paper_national; writes figures/table_confirm.tex
    python3 scripts/table_confirm.py --confirm DIR --out FILE   # another folder (trials)

Reads the committed outputs of the confirmation (national_s1_confirm/audit/audit.json from
cgm_ml.eval.confirm_audit and national_s1_confirm/contrast.json from cgm_ml.eval.region_contrast),
fine-tuned rater only, as the plan decides with it alone:
- repairs visible (V-H1, the prerequisite): the repair AUROC with its site-unit interval, one-sided
  p against 0.5 below 0.05;
- recorded worsening of cracking within regions (V-H2), corrosion in the other seven regions minus
  Hokkaido and Shikoku (V-H3) and corrosion within the other seven regions (V-H4), each with its
  region-stratified interval and the decision after Holm's correction over the three.
A question with fewer than 15 recorded worsenings is "Not tested"; when the prerequisite fails,
the three are "Not decided". Until both files exist, one row says the results are pending. The
FY2025 bridges are counted from the plan, not from the outputs.
"""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
CONFIRM = M / "national_s1_confirm"
RATER = "E7"
SRC_PLAN = "docs/research/2026-11-30_national_s1_confirm_preregistration.md"
SRC = "docs/research/measurements/national_s1_confirm/{}"
PENDING = "Four questions (Results) & \\TODO{results} & \\TODO{decisions} \\\\"
QUESTIONS = [
    ("V-H2", "cracking", "Worsening of concrete cracking visible, within regions", 0.5),
    ("V-H3", "corrosion_difference",
     "Corrosion worsening: other seven regions minus Hokkaido and Shikoku, $>0$", 0.0),
    ("V-H4", "corrosion_other", "Worsening of corrosion visible, other seven regions", 0.5),
]  # fmt: skip


def fmt(q: dict, signed: bool) -> str:
    def one(v: float) -> str:
        return f"{v:.3f}".replace("-", "$-$")

    if not all(math.isfinite(q.get(k, float("nan"))) for k in ("estimate", "low", "high")):
        return "no value"
    return f"{one(q['estimate'])} ({one(q['low'])} to {one(q['high'])})" if signed else (
        f"{one(q['estimate'])} ({one(q['low'])}--{one(q['high'])})")  # fmt: skip


def decision(d: dict, interpreted: bool) -> str:
    if not d.get("tested"):
        return "Not tested (fewer than 15 worsenings)"
    if not interpreted:
        return "Not decided (prerequisite not met)"
    p = d["p_holm"]
    p_text = "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"  # noqa: PLR2004
    return f"{'Supported' if d['supported'] else 'Not supported'} (Holm {p_text})"


def rows(folder: Path) -> list[str]:
    audit_path, contrast_path = folder / "audit" / "audit.json", folder / "contrast.json"
    if not (audit_path.is_file() and contrast_path.is_file()):
        return [PENDING]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))["raters"][RATER]
    contrast = json.loads(contrast_path.read_text(encoding="utf-8"))["raters"][RATER]
    h1 = audit["decisions"]["H1"]
    decided = contrast["decisions"]
    out = [f"Repairs visible (prerequisite) & {fmt(audit['overall']['repair_auroc'], False)} & "
           f"{'Supported' if h1['supported'] else 'Not supported'} \\\\ % src: "
           f"{SRC.format('audit/audit.json')}"]  # fmt: skip
    for key, field, label, null in QUESTIONS:
        out.append(f"{label} & {fmt(contrast[field], signed=null == 0.0)} & "
                   f"{decision(decided[key], bool(decided['interpreted']))} \\\\ % src: "
                   f"{SRC.format('contrast.json')}")  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--confirm", type=Path, default=CONFIRM)
    parser.add_argument("--out", type=Path, default=HERE / "figures" / "table_confirm.tex")
    args = parser.parse_args()
    lines = [f"% written by scripts/table_confirm.py from the confirmation's outputs; see {SRC_PLAN}",
             *rows(args.confirm), ""]  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
