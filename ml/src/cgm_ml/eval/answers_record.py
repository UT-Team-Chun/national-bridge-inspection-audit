r"""The answers record of a confirmation (step 7): the sha256 of every answer file and the pairs.

    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.answers_record --config configs/audit_confirm.yaml \
           --out ../docs/research/measurements/national_s1_confirm/answers_sha256.json

The confirmation pre-registration (``docs/research/2026-11-30_national_s1_confirm_preregistration.md``,
section 7, step 7) commits, before the audit, a record of the answer files and the pairs files
(``pairs/cross.jsonl.gz``, ``pairs/within.jsonl.gz``) as paths relative to the config's root ->
sha256; ``region_contrast.check_answers`` and ``confirm_audit`` refuse other files. The addendum
on bulk units (``docs/research/2026-12-01_national_s1_confirm_bulk_addendum.md``, section 7)
adds the extraction's photograph blocks (``blocks.jsonl.gz``), which ``bulk_contrast describe``
reads for the previous photographs' sizes; it must be in the record before ``confirm_audit``
runs, since the audit keeps the record's own sha256.

Every file the config names (greedy and samples, every rater) must exist and be non-empty, and
so must the pairs and the blocks; otherwise nothing is written. Refuses to overwrite an existing
record. Prints the record.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import yaml

PAIRS_FILES = ("pairs/cross.jsonl.gz", "pairs/within.jsonl.gz")
BLOCKS = "blocks.jsonl.gz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(config: Path) -> dict[str, str]:
    """Relative path (to the config's root) -> sha256 of every answer file, the pairs and blocks."""
    spec = yaml.safe_load(config.read_text(encoding="utf-8"))
    root = (config.parent / spec["root"]).resolve()
    names = [rel for rater in spec["raters"].values()
             for kind in ("greedy", "samples") for rel in rater.get(kind, [])]  # fmt: skip
    names += [*PAIRS_FILES, BLOCKS]
    missing = [
        rel for rel in names if not (root / rel).is_file() or not (root / rel).stat().st_size
    ]
    if missing:
        msg = f"refused: missing or empty under {root}: {', '.join(missing)}"
        raise SystemExit(msg)
    return {rel: _sha256(root / rel) for rel in names}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        msg = f"refused: {args.out} exists; the record is written once, before the audit"
        raise SystemExit(msg)
    out = record(args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
