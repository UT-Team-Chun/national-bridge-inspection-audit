r"""The national S1 confirmation cohort's pairs and inference rows, from its FY2025 PDFs.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.datasets.xroad_confirm --photos ../data/xroad/photos/confirm2025 \
        --salt ../data/xroad/photos/SALT

``cgm_ml.datasets.xroad_pairs`` builds the pairs as it did for the national S1, with what the
confirmation pre-registration (``docs/research/2026-11-30_national_s1_confirm_preregistration.md``)
fixes for this cohort:

- the inspection window is FY2025 (``WINDOW``), the year of the cohort's reports
  (``xroad_pairs.record_reasons`` reads the module's window when it is called);
- the places are the cohort's bureaus only (the extraction's ``places.json``; no office table), so
  a unit joins bridges within 300 m and bridges that share an image;
- the inference rows are only the photographs the audit reads: each cross damage's first current
  and first previous photograph, and the first two current photographs of ``WITHIN_SAMPLE``
  within-inspection damages with a damage type (the audit skips the others) drawn in salted order
  (the noise floor); ``within.jsonl.gz`` keeps those damages only.

The rows go to ``export/{current,previous}/rows.jsonl`` with their images; the shards Miyabi reads
are packed after Kanto's reproduction rows are added (``s_20261130_xroad_confirm_check_rows``, then
``cgm_ml.datasets.pack_rows`` on ``rows_all.jsonl``). Refuses to run unless the confirmation
pre-registration is final (``alg.core.inspection_record.freeze.check_final``: the document, every
project file this module runs and the selection) and the salt is the one its final record names.
"""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from alg.core.inspection_record.freeze import check_final
from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets import xroad_pairs
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz, write_jsonl_gz

WINDOW = (date(2025, 4, 1), date(2026, 3, 31))  # FY2025
WITHIN_SAMPLE = 3000
REPO = Path(__file__).resolve().parents[4]
FINAL = REPO / "docs/research/measurements/national_s1_confirm/final.json"
SELECTION = "data/xroad/confirm2025/selection.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(salt_path: Path, final_path: Path = FINAL) -> None:
    """Refuse unless the pre-registration, this module's code, the selection and the salt are
    those made final."""
    final = check_final(final_path, REPO, [Path(__file__)], data=[SELECTION], files=["ml/uv.lock"])
    if final.get("salt_sha256") != _sha256(salt_path):
        msg = f"refused: the salt is not the one {final_path} names"
        raise SystemExit(msg)


def sample_within(within: Sequence[Mapping[str, Any]], salt: str) -> list[Mapping[str, Any]]:
    """``WITHIN_SAMPLE`` within-inspection damages with a type, in salted order (all if fewer)."""
    typed = [w for w in within if w.get("damage_type")]
    ranked = sorted(typed, key=lambda w: salted_digest(salt, "confirm-within", w["damage"]))
    return list(ranked[:WITHIN_SAMPLE])


def audited(
    cross: Sequence[Mapping[str, Any]], within: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The damages with only the photographs the audit reads: the first current and the first
    previous photograph of a cross damage, the first two current ones of a within damage."""
    c = [{**r, "current": r["current"][:1], "previous": r["previous"][:1]} for r in cross]
    w = [{**r, "current": r["current"][:2]} for r in within]
    return c, w


def build(
    blocks: Sequence[Mapping[str, Any]], places: Mapping[str, Mapping[str, Any]], salt: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """``xroad_pairs.build`` with the FY2025 window (the national S1's window is restored after)."""
    national = xroad_pairs.WINDOW
    xroad_pairs.WINDOW = WINDOW
    try:
        return xroad_pairs.build(blocks, places, salt)
    finally:
        xroad_pairs.WINDOW = national


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--photos", type=Path, required=True, help="the extraction's folder")
    parser.add_argument("--salt", type=Path, required=True, help="the salt file (never made here)")
    args = parser.parse_args(argv)
    gate(args.salt)
    salt = xroad_pairs.read_salt(args.salt, make=False)
    blocks = read_jsonl_gz(args.photos / "blocks.jsonl.gz")
    places = json.loads((args.photos / "places.json").read_text(encoding="utf-8"))
    cross, within, stats = build(blocks, places, salt)
    kept = sample_within(within, salt)
    stats.update(within_all=len(within), within_sampled=len(kept), window=[str(d) for d in WINDOW])
    stats["salt_sha256"] = _sha256(args.salt)
    current_rows, previous_rows, sources = xroad_pairs.rows(*audited(cross, kept))
    pairs = args.photos / "pairs"
    write_jsonl_gz(pairs / "cross.jsonl.gz", cross)
    write_jsonl_gz(pairs / "within.jsonl.gz", kept)
    for name, out_rows in (("current", current_rows), ("previous", previous_rows)):
        folder = args.photos / "export" / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "rows.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
        stats[f"rows_{name}"] = len(out_rows)
        stats[f"images_cached_{name}"] = xroad_pairs.cache(args.photos, out_rows, sources, folder)
    (pairs / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
