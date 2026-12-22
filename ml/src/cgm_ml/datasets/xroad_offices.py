r"""National S1: each registry bridge's office, name and area, for the pairs' units.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.datasets.xroad_offices --cache ../data/xroad/cache \\
        --registries <each deposit's registry.jsonl.gz> --out ../data/xroad/registry/offices.json

``xroad_pairs --offices`` forms site units as the Kanto splits do (``splits.site_groups``: bridges
of one office with the same name stem, or within 300 m of each other; pre-registration
``docs/research/2026-11-24_national_s1_preregistration.md``). The office is FY2019 form 0's
``office_value`` (``registry_score.office_of``, as the registry's site spread reads it), the name
its ``bridge_name``; the area is the regional bureau each registry row names. Reads the FY2019
forms and the deposits only, no FY2024 record. Writes facility ID -> {office, name, area} (the file
names bridges and stays on the NAS) and prints counts only.
"""

import argparse
import json
import urllib.parse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.registry import EARLIER
from cgm_ml.eval.registry_score import office_of


def name_of(cache: Path, fid: str, year: int = EARLIER) -> str | None:
    """The bridge's name (form 0's ``bridge_name``), or None when form 0 is not cached."""
    path = cache / "report" / str(year) / urllib.parse.quote(fid, safe="") / "0.json"
    if not path.exists():
        return None
    for r in json.loads(path.read_text(encoding="utf-8")).get("result") or []:
        name = str((r.get("basicinfo") or {}).get("bridge_name") or "").strip()
        if name:
            return name
    return None


def places(
    cache: Path, registries: Sequence[Path]
) -> tuple[dict[str, dict[str, str | None]], int]:
    """(facility ID -> {office, name, area} over every deposit, bridges named under two areas)."""
    out: dict[str, dict[str, str | None]] = {}
    conflicts = 0
    for path in registries:
        for row in read_jsonl_gz(path):
            fid, area = row["bridge"], row["area"]
            if fid in out:
                conflicts += out[fid]["area"] != area
                continue
            out[fid] = {"office": office_of(cache, fid), "name": name_of(cache, fid), "area": area}
    return dict(sorted(out.items())), conflicts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True, help="the xROAD cache")
    parser.add_argument("--registries", type=Path, nargs="+", required=True,
                        help="every deposit's registry.jsonl.gz")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True, help="JSON file (names bridges)")
    args = parser.parse_args(argv)
    table, conflicts = places(args.cache, args.registries)
    if conflicts:
        raise SystemExit(f"{conflicts} bridges are named under two areas")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with_office = [p for p in table.values() if p["office"]]
    print(json.dumps({
        "bridges": len(table), "with_office": len(with_office),
        "with_name": sum(1 for p in table.values() if p["name"]),
        "offices": len({(p["area"], p["office"]) for p in with_office}),
        "bridges_per_area": dict(sorted(Counter(str(p["area"]) for p in table.values()).items())),
    }, ensure_ascii=False))  # fmt: skip


if __name__ == "__main__":
    main()
