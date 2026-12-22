r"""The national S1 confirmation cohort's audit, behind the confirmation's gate.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.confirm_audit --config configs/audit_confirm.yaml \
        --pairs ../data/xroad/photos/confirm2025/pairs \
        --answers ../docs/research/measurements/national_s1_confirm/answers_sha256.json \
        --n-boot 10000 --out ../docs/research/measurements/national_s1_confirm/audit

The confirmation's V-H1 (repairs visible) and its described quantities come from
``cgm_ml.eval.audit`` (pre-registration
``docs/research/2026-11-30_national_s1_confirm_preregistration.md``). This runs it with
``--all-units`` only after the same checks as ``cgm_ml.eval.region_contrast``: the pre-registration
and this module's code are final, the config and the lock file are the pinned ones, the pairs are
the config root's, and the answers and the pairs have the sha256 committed before the analysis.
It then writes into ``audit.json`` which config and which answers record it ran with;
``region_contrast`` refuses an audit without them.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import yaml

from alg.core.inspection_record.freeze import check_final
from cgm_ml.eval import audit
from cgm_ml.eval.region_contrast import FINAL, REPO, SELECTION, check_answers


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True,
                        help="the committed sha256 of the answer and pairs files")  # fmt: skip
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config_rel = str(args.config.resolve().relative_to(REPO))
    check_final(FINAL, REPO, [Path(__file__)], data=[SELECTION], files=[config_rel, "ml/uv.lock"])
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    if args.pairs.resolve() != root / "pairs":
        msg = f"refused: the pairs must be the config root's ({root / 'pairs'})"
        raise SystemExit(msg)
    check_answers(args.answers, root, config["raters"])
    audit.main(["--config", str(args.config), "--pairs", str(args.pairs), "--all-units",
                "--n-boot", str(args.n_boot), "--out", str(args.out)])  # fmt: skip
    path = args.out / "audit.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["config"] = config_rel
    record["answers_record_sha256"] = hashlib.sha256(args.answers.read_bytes()).hexdigest()
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
