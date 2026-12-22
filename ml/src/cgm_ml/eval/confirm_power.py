r"""Power of the national S1 confirmation's tests at several cohort sizes, from the FY2024 cohort.

The confirmation (``docs/research/2026-11-30_national_s1_confirm_preregistration.md``) tests on new
bridges whether corrosion worsening follows the photographs less in Hokkaido and Shikoku than
elsewhere (V-H3, within-region AUROCs, ``cgm_ml.eval.region_contrast``). The national S1's FY2024
cohort gives the spread of that statistic: this resamples its sites within each region to each
plan's number of bridges (a site holds one or more bridges) and reports the standard deviation of
V-H3's difference, V-H4's AUROC and V-H2's cracking AUROC over the replicates, and the power of a
one-sided test for true differences of 0.05, 0.10 and 0.15 (normal approximation, at alpha 0.05
and at 0.025, Holm's middle step). Only the spread is taken from FY2024, not the effect, which the
exploration chose. E7's answers; counts and spreads only.

Usage (onprem_k8s):
  render_jobs.py script --project ml --node cpu_node_2 --root national/repo --no-secret \
      -- -m cgm_ml.eval.confirm_power
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import load_rater
from cgm_ml.eval.region_contrast import (
    CORROSION,
    CRACKING,
    FOCUS,
    visible_changes,
    within_region_auroc,
)

REPO = Path(__file__).resolve().parents[4]
CONFIG = REPO / "ml/configs/audit_national.yaml"
PAIRS = REPO / "data/xroad/photos/registry/pairs"
OUT = REPO / "docs/research/measurements/national_s1_confirm/power.json"
ELIGIBLE = {"北海道": 806, "東北": 809, "北陸": 516, "中部": 927, "近畿": 610, "中国": 913,
            "四国": 578, "九州": 777, "沖縄": 70}  # the selection's eligible bridges (twins out)  # fmt: skip
PLANS = {
    "A: 150 per bureau": {r: min(150, n) for r, n in ELIGIBLE.items()},
    "B: all of Hokkaido and Shikoku, 150 elsewhere": {
        r: (n if r in FOCUS else min(150, n)) for r, n in ELIGIBLE.items()
    },
    "C: all of Hokkaido and Shikoku, 300 elsewhere": {
        r: (n if r in FOCUS else min(300, n)) for r, n in ELIGIBLE.items()
    },
}
REPLICATES = 400
GAPS = (0.05, 0.10, 0.15)


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    root = (CONFIG.parent / config["root"]).resolve()
    cross = read_jsonl_gz(PAIRS / "cross.jsonl.gz")
    kept, change, delta = visible_changes(cross, load_rater(config["raters"]["E7"], root))
    area = np.array([str(r.get("area")) for r in kept])
    damage_type = np.array([str(r["damage_type"]) for r in kept])
    focus = np.isin(area, FOCUS)
    other_f = within_region_auroc(change, delta, (damage_type == CORROSION) & ~focus, area)
    focus_f = within_region_auroc(change, delta, (damage_type == CORROSION) & focus, area)
    crack_f = within_region_auroc(change, delta, damage_type == CRACKING, area)
    rows_of: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    bridges_of: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for k, r in enumerate(kept):
        rows_of[area[k]][str(r["unit"])].append(k)
        bridges_of[area[k]][str(r["unit"])].add(str(r["bridge"]))
    rng = np.random.default_rng(0)
    z = NormalDist()
    report: dict[str, object] = {"replicates": REPLICATES, "rater": "E7", "plans": {}}
    for name, plan in PLANS.items():
        diffs, others, cracks = [], [], []
        for _ in range(REPLICATES):
            idx: list[int] = []
            for region, units in rows_of.items():
                names = sorted(units)
                want, got = plan.get(region, 0), 0
                while got < want:
                    u = names[int(rng.integers(0, len(names)))]
                    idx.extend(units[u])
                    got += len(bridges_of[region][u])
            i = np.array(idx, dtype=np.int64)
            diffs.append(other_f(i) - focus_f(i))
            others.append(other_f(i))
            cracks.append(crack_f(i))
        sd = {k: float(np.nanstd(v)) for k, v in
              (("difference", diffs), ("corrosion_other", others), ("cracking", cracks))}  # fmt: skip
        power = {f"gap {g:.2f} alpha {a}": round(1 - z.cdf(z.inv_cdf(1 - a) - g / sd["difference"]), 3)
                 for g in GAPS for a in (0.05, 0.025)}  # fmt: skip
        report["plans"][name] = {"bridges": sum(plan.values()), "sd": sd, "power_v_h3": power}
        print(name, report["plans"][name], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
