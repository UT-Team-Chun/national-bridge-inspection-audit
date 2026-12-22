r"""The national forecast registry: FY2024 element records forecast from FY2019 ones, deposited first.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.registry build --cache ../data/xroad/cache \\
        --sample ../data/xroad/registry/sample.json --out ../data/derived/inspection_vlm/v1/registry/v0

National plan, upgrade 1. On 2026-11-22 xROAD lists the bridges inspected in FY2024 but serves
none of their reports, so a forecast made now from FY2019 records alone is blind to the outcome.

- **Inputs**: the FY2019 forms 11 (main members) and 12 (other members) of the sampled bridges
  (``s_20261122_xroad_registry_fetch.py``), read from the xROAD cache. An element row's key is
  (bridge, span, member code, element number, damage type); its state is the grade and whether a
  measured value was written.
- **Training**: the Kanto element panel (``cgm_ml.datasets.element_panel``; FY2019 -> FY2024,
  every bridge with key coverage >= 0.8, fit and confirm alike: the registry tests transfer to
  other regions, not Kanto), with the same records-only features computed the same way on both
  sources: damage type, member code, earlier grade, whether a value was measured, the earlier
  record around the key (the element's other types, the member in its span, the bridge) and the
  element's place and neighbours (``panel_forecast.add_position``'s definitions, spans without
  their division). No office, no bridge covariates (xROAD's forms do not carry them).
- **Models**: ``table`` (rates per damage type x member x earlier grade, shrunk as in
  ``panel_forecast.TransitionTable``) and ``record`` (gradient boosting on the features).
- **Outcomes** (scored once FY2024 reports open): ``new`` (graded a, graded b-e in FY2024) and
  ``worse`` (graded b-d, graded more severe on the type's scale), as in ``panel_forecast``.

Written to ``--out`` (on the NAS; it names bridges): ``registry.jsonl.gz`` (per key: the key,
its salted hash, the earlier grade, and each model's probability of each outcome),
``manifest.json`` (counts, the vocabulary overlap between Kanto and xROAD, the models'
settings, and the sha256 of the registry file, the panel and this module). The manifest, which
names nothing, is what gets committed and pushed: the time of that push is the deposit.
"""

import argparse
import gzip
import hashlib
import json
import math
import urllib.parse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.element_panel import NO_DAMAGE_ROW
from cgm_ml.datasets.inspection_pairs import ROOT, severity
from cgm_ml.eval.panel_forecast import EPS, SMOOTH, _boost, element_parts

Array = NDArray[np.float64]
PANEL = ROOT / "panel" / "elements.jsonl.gz"
OUTCOMES = ("new", "worse")
NO_DAMAGE_TYPE = "NON"  # xROAD writes an element without damage as one row of this type
EARLIER = 2019
SALT = "national-registry-v0"
MIN_COVERAGE = 0.8
FORMS = (11, 12)


# ------------------------------------------------------------------------------- common rows
def _grade(value: object) -> str | None:
    text = str(value or "").strip().lower()
    return text if text in DEGREES else None


def outcome(earlier: str | None, later: str | None, kind: str, name: str) -> int | None:
    """``new`` or ``worse`` of one key from its two grades (None when it does not take part)."""
    if earlier not in DEGREES or later not in DEGREES:
        return None
    if name == "new":
        return int(later != DEGREES[0]) if earlier == DEGREES[0] else None
    if earlier not in ("b", "c", "d"):
        return None
    return int(severity(kind, later) > severity(kind, earlier))


def xroad_raw_rows(
    cache: Path, fid: str, year: int = EARLIER, forms: Sequence[int] = FORMS
) -> list[dict[str, Any]]:
    """Every element row of one bridge's ``forms`` (11 and 12) of ``year`` (NON rows included)."""
    folder = cache / "report" / str(year) / urllib.parse.quote(fid, safe="")
    rows = []
    for form in forms:
        path = folder / f"{form}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for result in data.get("result") or []:
            for key, spans in result.items():
                if key == "nendo" or not isinstance(spans, list):
                    continue
                for span in spans:
                    if not isinstance(span, dict):
                        continue
                    span_no = str(span.get("diameter", "")).strip()
                    for inner in span.values():
                        if not isinstance(inner, list):
                            continue
                        for r in inner:
                            if not isinstance(r, dict):
                                continue
                            rows.append({
                                "bridge": fid, "span": span_no,
                                "member_code": str(r.get("part_material_code") or "").strip(),
                                "element": str(r.get("element_no") or "").strip(),
                                "damage_type": str(r.get("damage_type_value") or "").strip(),
                                "grade": _grade(r.get("damage_level")),
                                "measured": bool(str(r.get("fixed_get_value") or "").strip()),
                                "value": str(r.get("fixed_get_value") or "").strip(),
                                "value_unit": str(r.get("fixed_get_unit") or "").strip(),
                            })  # fmt: skip
    return rows


def xroad_rows(cache: Path, fid: str, year: int = EARLIER) -> list[dict[str, Any]]:
    """Typed element rows of one bridge's forms 11 and 12 of ``year``, folded per key."""
    return fold(xroad_raw_rows(cache, fid, year))


def fold(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per key: the most severe grade wins (as the element panel folds)."""
    best: dict[tuple[str, ...], dict[str, Any]] = {}
    for r in rows:
        if not r["damage_type"] or not r["member_code"] or r["damage_type"] == NO_DAMAGE_TYPE:
            continue
        key = (r["bridge"], r["span"], r["member_code"], r["element"], r["damage_type"])
        rank = -1 if r["grade"] is None else DEGREES.index(r["grade"])
        old = best.get(key)
        if old is None or rank > old["_rank"]:
            best[key] = {**r, "_rank": rank}
    return [{k: v for k, v in r.items() if k != "_rank"} for r in best.values()]


def kanto_rows(
    panel: Path, min_coverage: float = MIN_COVERAGE, *, all_keys: bool = False
) -> list[dict[str, Any]]:
    """The panel's keys as earlier rows (spans without their division) with both outcomes.

    v0 and v0.1 (``all_keys`` false) keep only keys found in both cycles, including keys whose
    earlier grade stands in from a code-98 row: both depend on the later record, and the features
    are computed on these rows (the change log of 2026-11-23). With ``all_keys`` (v1) every key
    with an earlier record takes part in the features, a key whose earlier grade stands in from a
    code-98 row is left out, and a key without a later record gets no outcome (``y`` None)."""
    out = []
    with gzip.open(panel, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cov = row.get("key_coverage")
            p, c = row.get("previous"), row.get("current")
            if not row.get("role") or cov is None or cov < min_coverage or not p:
                continue
            if not all_keys and not c:
                continue
            if all_keys and p.get("source") == NO_DAMAGE_ROW:
                continue
            kind = row.get("damage_type") or ""
            g0 = _grade(p.get("grade"))
            if not c:
                out.append({
                    "bridge": row["bridge"], "span": str(row["span"]),
                    "member_code": str(row.get("member_code") or ""), "element": str(row["element"]),
                    "damage_type": kind, "grade": g0, "measured": bool(p.get("measured")),
                    "stood_in": False, "y": dict.fromkeys(OUTCOMES),
                })  # fmt: skip
                continue
            g1 = _grade(c.get("grade"))
            out.append({
                "bridge": row["bridge"], "span": str(row["span"]),
                "member_code": str(row.get("member_code") or ""), "element": str(row["element"]),
                "damage_type": kind, "grade": g0, "measured": bool(p.get("measured")),
                "stood_in": p.get("source") == NO_DAMAGE_ROW,
                "y": {name: outcome(g0, g1, kind, name) for name in OUTCOMES},
            })  # fmt: skip
    return out


# ---------------------------------------------------------------------------------- features
NUMERIC = ("severity0", "measured0", "el_damaged", "el_worst", "ms_share", "ms_worst",
           "br_share", "br_severe", "br_keys", "pos_a_rel", "pos_b_rel", "pos_a_edge",
           "pos_b_edge", "n_a", "n_b", "nb_found", "nb_same_damaged", "nb_same_worst",
           "nb_any_damaged")  # fmt: skip
CATEGORICAL = ("damage_type", "member_code", "grade0")


def _sev(r: Mapping[str, Any]) -> float | None:
    return None if r["grade"] is None else severity(r["damage_type"], r["grade"])


def add_features(rows: Sequence[dict[str, Any]]) -> None:  # noqa: C901, PLR0912
    """Records-only features of each row from the rows of the same bridge (earlier cycle)."""
    element: dict[tuple[str, ...], list[tuple[str, float]]] = defaultdict(list)
    member: dict[tuple[str, ...], list[float]] = defaultdict(list)
    bridge: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    grid: dict[tuple[str, ...], dict[tuple[int, int], dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        s = _sev(r)
        if s is None:
            continue
        element[(r["bridge"], r["span"], r["member_code"], r["element"])].append(
            (r["damage_type"], s)
        )
        member[(r["bridge"], r["span"], r["member_code"])].append(s)
        bridge[r["bridge"]].append((s, r["grade"] in ("d", "e")))
        parts = element_parts(r["element"])
        if parts:
            grid[(r["bridge"], r["span"], r["member_code"])][parts][r["damage_type"]] = s
    bounds = {}
    for g, cells in grid.items():
        a = [p[0] for p in cells]
        b = [p[1] for p in cells]
        bounds[g] = (min(a), max(a), min(b), max(b), len(set(a)), len(set(b)))
    for r in rows:
        others = [s for t, s in element.get((r["bridge"], r["span"], r["member_code"], r["element"]), [])
                  if t != r["damage_type"]]  # fmt: skip
        ms = member.get((r["bridge"], r["span"], r["member_code"]), [])
        br = bridge.get(r["bridge"], [])
        f = {"severity0": _sev(r) or 0.0, "measured0": float(r["measured"]),
             "el_damaged": float(sum(s > 0 for s in others)), "el_worst": max(others, default=0.0),
             "ms_share": sum(s > 0 for s in ms) / len(ms) if ms else 0.0,
             "ms_worst": max(ms, default=0.0),
             "br_share": sum(s > 0 for s, _ in br) / len(br) if br else 0.0,
             "br_severe": float(sum(x for _, x in br)), "br_keys": float(len(br))}  # fmt: skip
        g = (r["bridge"], r["span"], r["member_code"])
        parts = element_parts(r["element"])
        if parts is None or g not in bounds:
            f.update(dict.fromkeys(NUMERIC[9:], math.nan))
        else:
            a0, a1, b0, b1, na, nb = bounds[g]
            a, b = parts
            cells = grid[g]
            near = [
                cells[q] for q in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)) if q in cells
            ]
            same = [n[r["damage_type"]] for n in near if r["damage_type"] in n]
            f.update({"pos_a_rel": (a - a0) / (a1 - a0) if a1 > a0 else 0.5,
                      "pos_b_rel": (b - b0) / (b1 - b0) if b1 > b0 else 0.5,
                      "pos_a_edge": float(a in (a0, a1)), "pos_b_edge": float(b in (b0, b1)),
                      "n_a": float(na), "n_b": float(nb), "nb_found": float(len(near)),
                      "nb_same_damaged": float(sum(s > 0 for s in same)),
                      "nb_same_worst": max(same, default=0.0),
                      "nb_any_damaged": float(sum(any(v > 0 for v in n.values()) for n in near))})  # fmt: skip
        r["features"] = f


def design(rows: Sequence[Mapping[str, Any]]) -> tuple[NDArray[Any], Array]:
    cats = np.array(
        [[r["damage_type"], r["member_code"], r["grade"] or ""] for r in rows], dtype=object
    )
    nums = np.array([[r["features"][k] for k in NUMERIC] for r in rows], dtype=float)
    return cats, nums


# ------------------------------------------------------------------------------------- models
class Table:
    """Rates per (damage type, member, earlier grade), shrunk toward (type, grade), then overall."""

    def fit(self, rows: Sequence[Mapping[str, Any]], y: NDArray[np.int64]) -> "Table":
        self.overall = float(y.mean())
        self.fine: dict[tuple[str, ...], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.coarse: dict[tuple[str, ...], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for r, yi in zip(rows, y, strict=True):
            for table, key in ((self.fine, (r["damage_type"], r["member_code"], r["grade"])),
                               (self.coarse, (r["damage_type"], r["grade"]))):  # fmt: skip
                table[key][0] += yi
                table[key][1] += 1
        return self

    def predict(self, rows: Sequence[Mapping[str, Any]]) -> Array:
        out = np.empty(len(rows))
        for i, r in enumerate(rows):
            hit, n = self.coarse.get((r["damage_type"], r["grade"]), (0.0, 0.0))
            mid = (hit + SMOOTH * self.overall) / (n + SMOOTH)
            hit, n = self.fine.get((r["damage_type"], r["member_code"], r["grade"]), (0.0, 0.0))
            out[i] = (hit + SMOOTH * mid) / (n + SMOOTH)
        return np.clip(out, EPS, 1 - EPS)


def forecast(train: Sequence[Mapping[str, Any]], target: Sequence[Mapping[str, Any]], name: str,
             seed: int = 0) -> dict[str, Array]:  # fmt: skip
    """Each model trained on the Kanto rows taking part in ``name``, applied to ``target``."""
    part = [r for r in train if r["y"][name] is not None]
    y = np.array([r["y"][name] for r in part], dtype=np.int64)
    cat_tr, num_tr = design(part)
    cat_te, num_te = design(target)
    return {"table": Table().fit(part, y).predict(target),
            "record": _boost(cat_tr, num_tr, y, cat_te, num_te, seed)}  # fmt: skip


def takes_part(r: Mapping[str, Any], name: str) -> bool:
    """Whether a FY2019 row can have outcome ``name`` (its earlier grade allows it)."""
    return r["grade"] == DEGREES[0] if name == "new" else r["grade"] in ("b", "c", "d")


def key_hash(r: Mapping[str, Any]) -> str:
    key = "|".join([r["bridge"], r["span"], r["member_code"], r["element"], r["damage_type"]])
    return hashlib.sha256(f"{SALT}|{key}".encode()).hexdigest()[:20]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build"])
    parser.add_argument("--cache", type=Path, required=True, help="the xROAD cache")
    parser.add_argument("--sample", type=Path, required=True, help="the fetcher's sample.json")
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outcomes", nargs="+", choices=OUTCOMES, default=["worse"],
                        help="v0 deposits worsening only: xROAD writes undamaged elements as one "
                             "NON row, so new damage per element and type is not defined alike")  # fmt: skip
    args = parser.parse_args(argv)
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    target: list[dict[str, Any]] = []
    per_area: dict[str, dict[str, int]] = {}
    for area, a in sample["areas"].items():
        bridges = [
            fid for fid, s in a["status"].items() if s.get("11") == "ok" and s.get("12") == "ok"
        ]
        rows = [r for fid in bridges for r in xroad_rows(args.cache, fid)]
        for r in rows:
            r["area"] = area
        per_area[area] = {"bridges": len(bridges), "keys": len(rows),
                          "keys_b_to_d": sum(r["grade"] in ("b", "c", "d") for r in rows)}  # fmt: skip
        target += rows
    train = kanto_rows(args.panel)
    add_features(train)
    add_features(target)
    vocab = {}
    for field in ("damage_type", "member_code"):
        k, x = Counter(r[field] for r in train), Counter(r[field] for r in target)
        vocab[field] = {"kanto": len(k), "xroad": len(x),
                        "xroad_keys_with_a_kanto_value": round(sum(n for v, n in x.items() if v in k)
                                                               / max(sum(x.values()), 1), 4),
                        "xroad_values_not_in_kanto": sorted(v for v in x if v not in k)[:30]}  # fmt: skip
    probs: dict[str, dict[str, Array]] = {}
    for name in args.outcomes:
        rows = [r for r in target if takes_part(r, name)]
        probs[name] = {"rows": rows, **forecast(train, rows, name, args.seed)}  # type: ignore[dict-item]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "registry.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for name in args.outcomes:
            block = probs[name]
            for i, r in enumerate(block["rows"]):  # type: ignore[arg-type]
                f.write(json.dumps({"outcome": name, "key_hash": key_hash(r), "area": r["area"],
                                    "bridge": r["bridge"], "span": r["span"],
                                    "member_code": r["member_code"], "element": r["element"],
                                    "damage_type": r["damage_type"], "grade_2019": r["grade"],
                                    "p_table": round(float(block["table"][i]), 6),
                                    "p_record": round(float(block["record"][i]), 6)},
                                   ensure_ascii=False) + "\n")  # fmt: skip
    manifest = {
        "registry": "national forecast registry v0", "earlier_year": EARLIER, "target_year": 2024,
        "fy2024_reports_open_at_fetch": sample.get("fy2024_reports_open"),
        "sample_run_at": sample.get("run_at"), "areas": per_area,
        "keys_per_outcome": {n: len(probs[n]["rows"]) for n in args.outcomes},  # type: ignore[arg-type]
        "outcomes": args.outcomes,
        "kanto_training_rows": len(train), "vocabulary": vocab,
        "models": {"table": f"shrunk rates, {SMOOTH} pseudo-counts per level",
                   "record": "panel_forecast._boost (HGB, 300 iterations) on CATEGORICAL+NUMERIC"},
        "features": {"categorical": CATEGORICAL, "numeric": NUMERIC},
        "sha256": {"registry": sha256(path), "panel": sha256(args.panel),
                   "module": sha256(Path(__file__)), "sample": sha256(args.sample)},
    }  # fmt: skip
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                            encoding="utf-8")  # fmt: skip
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
