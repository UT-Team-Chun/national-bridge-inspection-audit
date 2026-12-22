r"""Scoring the national forecast registry once its target year is public (the registered rules).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.registry_score \\
        --deposit ../docs/research/measurements/national_registry/v0/manifest.json \\
                  ../data/derived/inspection_vlm/v1/registry/v0/registry.jsonl.gz \\
        --deposit ../docs/research/measurements/national_registry/v0.1/manifest.json \\
                  ../data/derived/inspection_vlm/v1/registry/v0.1/registry.jsonl.gz \\
        --cache ../data/xroad/cache --out ../data/derived/inspection_vlm/v1/registry/score/score.json

Pre-registration: docs/research/2026-11-22_national_registry_preregistration.md, sections 2 and
5. This code is committed before any FY2024 report exists; if FY2024's forms change shape, only
the reading may be adapted (committed before any outcome is computed), never these rules.

The years come from the deposits' manifests (``earlier_year`` and ``target_year``; a manifest
without them is read as FY2019 and FY2024), and every deposit scored together must have the same
ones; scoring stops when every deposit was left out. Below,
FY2019 and FY2024 stand for the earlier and the target year. A deposit counts only if its last
fetch found the target closed: FY2024's reports for v0 and v0.1, the target year's list for a later
deposit (v1: FY2026). R-H1 (v0's own keys) is scored only for FY2019 -> FY2024 deposits.

- **Deposits**, oldest first, each as its committed manifest and its registry file. A registry
  whose sha256 is not the one in its manifest stops the run; a deposit made while FY2024 reports
  were open is left out. Each forecast keeps the value of the first deposit holding it, model by
  model.
- **Rows**: FY2024 forms 11 and 12 of each deposited bridge, read as the deposits read FY2019
  (``registry.xroad_raw_rows``). Rows without a member code or a damage type are not element rows
  (xROAD writes an element it could not see as 不可視, without a type); rows graded outside a-e
  count for coverage but not for outcomes. Without FY2024 form 11 a bridge is not scored; without
  form 12 only, the FY2019 rows of form 12 are left out on both sides.
- **FY2024 from the PDF** (``--later-pdf-rows``; pre-registration, change log of 2026-11-23):
  xROAD serves FY2024 only as the whole-report PDF. The backend's reader
  (``alg.core.inspection_record.xroad_pdf``, checked on Kanto bridges before any registry
  bridge's PDF was requested) writes each bridge's rows as a JSON form laid out like the cache
  (``report/2024/<bridge>/11.json``). The PDF does not separate forms 11 and 12, so that file
  holds the rows of both and the FY2019 rows of both forms are compared; the rows are read as
  above. A bridge whose PDF was not read is not scored.
- **Worsening** (section 2, refined in 5.3): key coverage as on the Kanto panel (the share of the
  FY2019 typed keys found among the FY2024 typed keys) must be at least 0.8. A key's FY2024 grade
  is its most severe graded row; a key without one, on an element with a NON row, is grade a;
  otherwise the key is not found.
- **New damage per element** (5.3): element coverage (the FY2019 elements listed in FY2024, NON
  rows included) must be at least 0.8. The outcome is 1 if a FY2024 typed row of the element is
  graded b-e, 0 if it has a graded row (NON, or typed rows graded a) and none b-e; an element not
  listed, or listed only with ungraded rows, is not scored.
- **National site spread** (N-S7, section 3; N-S7-new, 5.6): the SD of a random intercept per
  bridge within its office (``panel_forecast.heterogeneity``, offices' own intercepts in the
  offset), over the deposited ``table`` forecasts, for worsening and for new damage; the office is
  FY2019 form 0's ``office_value``, and forecasts of a bridge without one are left out.
- **National carry-over** (N-S8, section 3): on typed keys found in both years (bridges with key
  coverage at least 0.8; each key's most severe row, as the Kanto panel folds), measured values
  with numbers in both years: the share repeated number for number against the chance level in
  strata of bridge x damage type x unit (``inherit.strata_bootstrap``, bridges resampled), and
  the offices' spread against office labels permuted between bridges (described).
- **Tests**: R-H1 (worsening, v0's forecasts on v0's keys: the table's AUROC, 95% interval from
  2,000 bridge resamples, lower bound above 0.60), R-H1-all (every deposited worsening key, the
  same), R-H2 (new damage, ``record``: lower bound above 0.55) and R-H3 (new damage, AUROC over
  pairs from the same area, ``record_climate`` minus ``record``, bridges resampled within areas:
  lower bound above 0); N-S7 and N-S7-new (the SD's profile-likelihood 95% lower bound above
  0.5); N-S8 (the repeated share minus the chance level, 95% lower bound above 0).

Writes ``--out`` (metrics and tests; names no bridge) and ``<out>.rows.jsonl.gz`` (each scored
forecast with its outcome; names bridges, NAS only).
"""

import argparse
import gzip
import json
import math
import urllib.parse
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval import registry as v0
from cgm_ml.eval.inherit import (
    N_BOOT_STRATA,
    N_PERM,
    _share,
    measured_value,
    office_heterogeneity,
    strata_bootstrap,
)
from cgm_ml.eval.panel_forecast import evaluate, heterogeneity
from cgm_ml.eval.registry_elements import (
    COMPARE,
    NATIONAL_COMPARE,
    WITHIN_AREA_PAIRS,
    elements_from_rows,
    within_strata,
)

LATER = 2024
R_BAR = 0.60  # R-H1 and R-H1-all: the AUROC's 95% lower bound must exceed it
R_BAR_NEW = 0.55  # R-H2 (from Kanto with offices held out: 0.637, 0.580 to 0.693)
N_BOOT = 2000
V0 = "national forecast registry v0"
V0_MODELS = ("p_table", "p_record")
SPREAD_BAR = 0.5  # N-S7 and N-S7-new: the SD's 95% lower bound must exceed it
MIN_BRIDGES_V1 = 300  # v1 (6.2): a test is decided only with this many scored bridges
MIN_EVENTS_V1 = 200  # and this many forecasts whose outcome is 1

Key = tuple[str, str, str, str, str]


def _key(r: Mapping[str, Any]) -> Key:
    return (r["bridge"], r["span"], r["member_code"], r["element"], r["damage_type"])


def later_state(
    cache: Path,
    fid: str,
    year: int = LATER,
    pdf_root: Path | None = None,
    earlier: int = v0.EARLIER,
) -> dict[str, Any] | None:
    """One bridge's later record (``year``; v0 and v0.1: FY2024) against its earlier one
    (``earlier``; FY2019) by the module's rules; None without the later form 11 (with
    ``pdf_root``: without the rows read from its PDF)."""
    if pdf_root is None:
        folder = cache / "report" / str(year) / urllib.parse.quote(fid, safe="")
        forms = tuple(f for f in v0.FORMS if (folder / f"{f}.json").exists())
        if v0.FORMS[0] not in forms:
            return None
        later_rows = v0.xroad_raw_rows(cache, fid, year, forms)
    else:  # the PDF holds forms 11 and 12 in one file: compare both FY2019 forms
        folder = pdf_root / "report" / str(year) / urllib.parse.quote(fid, safe="")
        if not (folder / f"{v0.FORMS[0]}.json").exists():
            return None
        forms = v0.FORMS
        later_rows = v0.xroad_raw_rows(pdf_root, fid, year, v0.FORMS[:1])
    earlier_rows = v0.xroad_raw_rows(cache, fid, earlier, forms)
    later_elements = elements_from_rows(later_rows)
    earlier_elements = elements_from_rows(earlier_rows)
    later_typed = {_key(r): r["grade"] for r in v0.fold(later_rows)}  # None: no graded row
    earlier_typed = [_key(r) for r in v0.fold(earlier_rows)]
    grade: dict[Key, str] = {}
    for k in earlier_typed:
        g, e = later_typed.get(k), later_elements.get(k[:4])
        if g is not None:
            grade[k] = g
        elif e is not None and e["non"]:
            grade[k] = DEGREES[0]
    found_elements = sum(k in later_elements for k in earlier_elements)
    found_keys = sum(k in later_typed for k in earlier_typed)
    later_rows_by_key = {_key(r): r for r in v0.fold(later_rows)}
    measured = []
    for r in v0.fold(earlier_rows):
        c = later_rows_by_key.get(_key(r))
        mp = measured_value(r["value"], r["value_unit"])
        mc = measured_value(c["value"], c["value_unit"]) if c else None
        if mp and mc:
            measured.append((f"{fid}|{r['damage_type']}|{mc[1]}", mp, mc))
    return {
        "forms": forms, "earlier_elements": set(earlier_elements), "measured_pairs": measured,
        "earlier_keys": set(earlier_typed), "elements": later_elements, "grade": grade,
        "element_coverage": found_elements / len(earlier_elements) if earlier_elements else 0.0,
        "key_coverage": found_keys / len(earlier_typed) if earlier_typed else 0.0,
    }  # fmt: skip


def outcome_of(r: Mapping[str, Any], b: Mapping[str, Any], min_coverage: float,
               years: tuple[int, int] = (v0.EARLIER, LATER)) -> tuple[int | None, str]:  # fmt: skip
    """One forecast's outcome in the later year of ``years`` (earlier, later), or None and the
    reason it is not scored."""
    earlier, later = years
    missing = f"form_missing_in_fy{later}"
    name = r["outcome"]
    element = (r["bridge"], r["span"], r["member_code"], r["element"])
    if name == "new_element":
        if element not in b["earlier_elements"]:
            return None, missing
        if b["element_coverage"] < min_coverage:
            return None, "bridge_renumbered"
        e = b["elements"].get(element)
        if e is None:
            return None, "not_listed"
        if not e["graded"]:
            return None, "ungraded"
        return int(e["worst"] > 0), "scored"
    key = _key(r)
    if key not in b["earlier_keys"]:
        return None, missing
    if b["key_coverage"] < min_coverage:
        return None, "bridge_renumbered"
    g = b["grade"].get(key)
    if g is None:
        return None, "not_found"
    y = v0.outcome(r[f"grade_{earlier}"], g, r["damage_type"], "worse")
    return (y, "scored") if y is not None else (None, "not_decided")


def score_rows(forecasts: Sequence[Mapping[str, Any]], states: Mapping[str, dict[str, Any] | None],
               min_coverage: float = v0.MIN_COVERAGE,
               years: tuple[int, int] = (v0.EARLIER, LATER)) -> tuple[list[dict[str, Any]], Counter[str]]:  # fmt: skip
    """Each forecast with its later outcome ``y`` where the rules decide one, and the counts."""
    out: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for r in forecasts:
        b = states[r["bridge"]]
        if b is None:
            counts[f"{r['outcome']}_bridge_not_fetched"] += 1
            continue
        y, why = outcome_of(r, b, min_coverage, years)
        counts[f"{r['outcome']}_{why}"] += 1
        if y is not None:
            out.append({**r, "y": y})
    return out, counts


def deposit_years(manifest: Mapping[str, Any]) -> tuple[int, int]:
    """A deposit's (earlier, target) years; a manifest without them is FY2019 -> FY2024."""
    return int(manifest.get("earlier_year", v0.EARLIER)), int(manifest.get("target_year", LATER))


def blind_at_fetch(manifest: Mapping[str, Any]) -> bool:
    """Whether the deposit's last fetch found its target closed: FY2024's reports (v0, v0.1), or a
    later target year's list (v1: FY2026) counted empty in every kept reply (the build's
    ``target_list_check``; pre-registration change log, 2026-12-04)."""
    if deposit_years(manifest)[1] == LATER:
        return manifest.get("fy2024_reports_open_at_fetch") is False
    check = manifest.get("target_list_check")
    replies = check.get("replies") if isinstance(check, Mapping) else None
    return (
        manifest.get("target_list_open_at_fetch") is False
        and isinstance(check, Mapping)
        and check.get("count") == 0
        and bool(replies)
        and all(isinstance(r, Mapping) and r.get("count") == 0 for r in replies)
    )


def load_deposits(
    pairs: Sequence[tuple[Path, Path]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], tuple[int, int]]:
    """Every forecast of the usable deposits, each keeping its first deposited value per model,
    and the deposits' (earlier, target) years, which must be the same for all of them."""
    combined: dict[tuple[str, str], dict[str, Any]] = {}
    report: list[dict[str, Any]] = []
    years: set[tuple[int, int]] = set()
    for manifest_path, registry_path in pairs:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        years.add(deposit_years(manifest))
        digest = v0.sha256(registry_path)
        if digest != manifest["sha256"]["registry"]:
            raise SystemExit(f"{registry_path}: sha256 {digest} is not the deposited "
                             f"{manifest['sha256']['registry']}")  # fmt: skip
        entry: dict[str, Any] = {"deposit": manifest["registry"], "registry_sha256": digest,
                                 "manifest_sha256": v0.sha256(manifest_path)}  # fmt: skip
        report.append(entry)
        if not blind_at_fetch(manifest):
            entry["left_out"] = "its target year was not found closed at its fetch"
            continue
        added = differing = 0
        with gzip.open(registry_path, "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                k = (r["outcome"], r["key_hash"])
                old = combined.get(k)
                if old is None:
                    combined[k] = {**r, "deposit": manifest["registry"]}
                    added += 1
                    continue
                for m, v in r.items():
                    if not m.startswith("p_"):
                        continue
                    if m not in old:
                        old[m] = v  # a model first deposited now
                    elif old[m] != v:
                        differing += 1  # the earlier value stands
        entry.update(forecasts_added=added, values_differing_from_earlier=differing)
    if len(years) != 1:
        raise SystemExit(f"deposits of different years cannot be scored together: {sorted(years)}")
    if all("left_out" in e for e in report):
        raise SystemExit("no deposit can be scored: every one was left out")
    (span,) = years
    if span == (v0.EARLIER, LATER) and not any(
        e["deposit"] == V0 and "left_out" not in e for e in report
    ):
        raise SystemExit("v0's deposit is required: R-H1 is scored on its forecasts")
    return list(combined.values()), report, span


def office_of(cache: Path, fid: str, year: int = v0.EARLIER) -> str | None:
    """The bridge's office (form 0's ``office_value``), or None when form 0 is not cached."""
    path = cache / "report" / str(year) / urllib.parse.quote(fid, safe="") / "0.json"
    if not path.exists():
        return None
    for r in json.loads(path.read_text(encoding="utf-8")).get("result") or []:
        office = str((r.get("basicinfo") or {}).get("office_value") or "").strip()
        if office:
            return office
    return None


def site_spread(rows: Sequence[Mapping[str, Any]], offices: Mapping[str, str | None],
                model: str) -> dict[str, Any] | None:  # fmt: skip
    """``heterogeneity`` with each bridge as the unit and its office, over ``p_<model>``."""
    part = [{**r, "unit": r["bridge"], "office": offices[r["bridge"]]} for r in rows
            if offices.get(r["bridge"]) and f"p_{model}" in r]  # fmt: skip
    if len({r["bridge"] for r in part}) < 2:  # noqa: PLR2004
        return None
    y = np.array([r["y"] for r in part], dtype=np.int64)
    p = np.array([r[f"p_{model}"] for r in part], dtype=float)
    out = heterogeneity(part, y, p)
    out.update(
        n=len(part),
        bridges=len({r["bridge"] for r in part}),
        offices=len({r["office"] for r in part}),
        left_out=len(rows) - len(part),
    )
    return out


def carry_over(states: Mapping[str, dict[str, Any] | None], offices: Mapping[str, str | None],
               seed: int, min_coverage: float = v0.MIN_COVERAGE) -> dict[str, Any]:  # fmt: skip
    """N-S8: measured values repeated number for number against the chance level, by bridge."""
    by_bridge = {fid: s["measured_pairs"] for fid, s in sorted(states.items())
                 if s is not None and s["key_coverage"] >= min_coverage and s["measured_pairs"]}  # fmt: skip
    hits = {b: sum(a == c for _, a, c in pairs) for b, pairs in by_bridge.items()}
    totals = {b: len(pairs) for b, pairs in by_bridge.items()}
    return {
        "exact_share": _share(hits, totals, seed),
        "vs_chance": strata_bootstrap(by_bridge, N_BOOT_STRATA, seed),
        "office_heterogeneity": office_heterogeneity(
            hits, totals, {b: offices.get(b) or "?" for b in by_bridge}, N_PERM, seed
        ),
    }


def _metrics(rows: Sequence[Mapping[str, Any]], n_boot: int, seed: int) -> dict[str, Any] | None:
    if not rows:
        return None
    # models every row has (a model deposited for only some forecasts is left out of the metrics)
    models = sorted(set.intersection(*({k.removeprefix("p_") for k in r if k.startswith("p_")}
                                       for r in rows)))  # fmt: skip
    y = np.array([r["y"] for r in rows], dtype=np.int64)
    preds = {m: np.array([r[f"p_{m}"] for r in rows], dtype=float) for m in models}
    return evaluate(rows, y, preds, n_boot=n_boot, seed=seed, group="bridge",
                    compare=(*COMPARE, *NATIONAL_COMPARE))  # fmt: skip


def _within_area(
    rows: Sequence[Mapping[str, Any]],
    n_boot: int,
    seed: int,
    pair: tuple[str, str] = ("record_climate", "record"),
) -> dict[str, Any] | None:
    """``pair[0]`` against ``pair[1]`` within areas (None without rows or without both models)."""
    return _within(rows, n_boot, seed, pair, "area")


def _within(rows: Sequence[Mapping[str, Any]], n_boot: int, seed: int, pair: tuple[str, str],
            strata: str) -> dict[str, Any] | None:  # fmt: skip
    """``pair[0]`` against ``pair[1]`` within ``strata`` (None without rows, or unless every row
    has both models)."""
    if not rows or not all(f"p_{m}" in r for r in rows for m in pair):
        return None
    y = np.array([r["y"] for r in rows], dtype=np.int64)
    preds = {m: np.array([r[f"p_{m}"] for r in rows], dtype=float) for m in pair}
    return within_strata(rows, y, preds, strata, n_boot, seed, pair=pair)


def _low(result: Mapping[str, Any] | None, *path: str) -> float | None:
    node: Any = result
    for p in path:
        if not isinstance(node, Mapping) or p not in node:
            return None
        node = node[p]
    low = node.get("low") if isinstance(node, Mapping) else None
    return float(low) if isinstance(low, int | float) and math.isfinite(low) else None


def score(pairs: Sequence[tuple[Path, Path]], cache: Path, n_boot: int = N_BOOT,
          seed: int = 0, pdf_root: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:  # fmt: skip
    """The registered scoring: metrics per outcome (bridge bootstrap) and R-H1 to R-H3."""
    forecasts, deposits, years = load_deposits(pairs)
    earlier, later = years
    states = {fid: later_state(cache, fid, later, pdf_root=pdf_root, earlier=earlier)
              for fid in sorted({r["bridge"] for r in forecasts})}  # fmt: skip
    scored, counts = score_rows(forecasts, states, years=years)
    worse = [r for r in scored if r["outcome"] == "worse"]
    worse_v0 = [{k: v for k, v in r.items() if not k.startswith("p_") or k in V0_MODELS}
                for r in worse if r["deposit"] == V0]  # fmt: skip
    new = [r for r in scored if r["outcome"] == "new_element"]
    result: dict[str, Any] = {
        "deposits": deposits, "years": {"earlier": earlier, "later": later},
        "counts": dict(sorted(counts.items())),
        "worse_v0": _metrics(worse_v0, n_boot, seed), "worse": _metrics(worse, n_boot, seed),
        "new_element": _metrics(new, n_boot, seed),
        "new_element_within_area": _within_area(new, n_boot, seed),
        "national_within_area": {
            name: {f"{a}_minus_{b}": _within_area(part, n_boot, seed, (a, b))
                   for a, b in WITHIN_AREA_PAIRS}
            for name, part in (("new_element", new), ("worse", worse))
        },
        "by_area": {area: {name: _metrics([r for r in part if r["area"] == area], n_boot, seed)
                           for name, part in (("worse", worse), ("new_element", new))}
                    for area in sorted({r["area"] for r in scored})},
    }  # fmt: skip
    offices = {fid: office_of(cache, fid, earlier) for fid in states}
    if years != (v0.EARLIER, LATER):  # v1, described: the same pair within offices
        pair = ("record_climate_national", "record")
        result["national_within_office"] = {
            name: _within([{**r, "office": offices[r["bridge"]]} for r in part
                           if offices.get(r["bridge"])], n_boot, seed, pair, "office")
            for name, part in (("new_element", new), ("worse", worse))
        }  # fmt: skip
    result["carry_over"] = carry_over(states, offices, seed)
    result["site_spread"] = {
        "worse_table": site_spread(worse, offices, "table"),
        "worse_record": site_spread(worse, offices, "record"),
        "new_element_table": site_spread(new, offices, "table"),
        "new_element_record_recal": site_spread(new, offices, "record_recal"),
    }
    within = "random_intercept_unit_within_office"
    # v1's R1-H3: the national-trained record_climate against the best Kanto-trained model of
    # FY2024 (record), within areas (as R-H3: a region's base rate cannot carry it)
    national = "record_climate_national_minus_record"
    if years == (v0.EARLIER, LATER):  # v0 and v0.1 (section 5.4)
        checks = {
            "R-H1": (_low(result["worse_v0"], "models", "table", "auroc"), R_BAR),
            "R-H1-all": (_low(result["worse"], "models", "table", "auroc"), R_BAR),
            "R-H2": (_low(result["new_element"], "models", "record", "auroc"), R_BAR_NEW),
            "R-H3": (_low(result["new_element_within_area"], "difference"), 0.0),
            "N-S7": (_low(result["site_spread"], "worse_table", within), SPREAD_BAR),
            "N-S7-new": (_low(result["site_spread"], "new_element_table", within), SPREAD_BAR),
            "N-S8": (_low(result["carry_over"], "vs_chance"), 0.0),
        }
    else:  # v1 (FY2021 -> FY2026; section 6 of the pre-registration)
        checks = {
            "R1-H1": (_low(result["worse"], "models", "table", "auroc"), R_BAR),
            "R1-H2": (_low(result["new_element"], "models", "record", "auroc"), R_BAR_NEW),
            "R1-H3-new": (
                _low(result["national_within_area"]["new_element"], national, "difference"),
                0.0,
            ),
            "R1-H3-worse": (
                _low(result["national_within_area"]["worse"], national, "difference"),
                0.0,
            ),
            "N1-S7": (_low(result["site_spread"], "worse_table", within), SPREAD_BAR),
            "N1-S7-new": (_low(result["site_spread"], "new_element_table", within), SPREAD_BAR),
            "N1-S8": (_low(result["carry_over"], "vs_chance"), 0.0),
        }
    result["hypotheses"] = {name: {"lower_bound": low, "bar": bar,
                                   "supported": None if low is None else low > bar}
                            for name, (low, bar) in checks.items()}  # fmt: skip
    if years != (v0.EARLIER, LATER):  # v1 (6.2): too few bridges or events -> not decided
        for name, h in result["hypotheses"].items():
            if name == "N1-S8":  # measured-value pairs: its own counts, reported with it
                continue
            outcome = "worse" if name in ("R1-H1", "R1-H3-worse", "N1-S7") else "new_element"
            metrics = result.get(outcome) or {}
            size = {"bridges": metrics.get("groups", 0), "events": metrics.get("events", 0)}
            h["data"] = size
            if size["bridges"] < MIN_BRIDGES_V1 or size["events"] < MIN_EVENTS_V1:
                h["supported"] = None
                h["not_decided"] = "too few bridges or events"
    return result, scored


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--deposit", nargs=2, type=Path, action="append", required=True,
                        metavar=("MANIFEST", "REGISTRY"), help="oldest first; v0 is required")  # fmt: skip
    parser.add_argument("--cache", type=Path, required=True, help="the xROAD cache")
    parser.add_argument("--later-pdf-rows", type=Path, default=None,
                        help="FY2024 rows read from the whole-report PDFs (see the module's notes)")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True, help="JSON file (names no bridge)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    pairs = [(m, r) for m, r in args.deposit]
    result, scored = score(pairs, args.cache, args.n_boot, args.seed, args.later_pdf_rows)
    result["sha256"] = {"module": v0.sha256(Path(__file__))}
    if args.later_pdf_rows is not None:
        manifest = args.later_pdf_rows / "manifest.json"
        result["sha256"]["later_pdf_rows_manifest"] = (
            v0.sha256(manifest) if manifest.exists() else None
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_jsonl_gz(args.out.with_suffix(".rows.jsonl.gz"), scored)  # names bridges: NAS only
    print(json.dumps({k: result[k] for k in ("deposits", "counts", "hypotheses")},
                     ensure_ascii=False, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
