r"""The national forecast registry v0.1: new damage per element, and climate for every forecast.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.registry_elements build --cache ../data/xroad/cache \\
        --sample ../data/xroad/registry/sample.json \\
        --climate-kanto ../data/derived/inspection_vlm/v1/climate/bridges.jsonl.gz \\
        --climate-cache ../data/derived/inspection_vlm/v1/climate/zips \\
        --out ../data/derived/inspection_vlm/v1/registry/v0.1

Version 0 (``cgm_ml.eval.registry``) deposited worsening per key. xROAD writes an element without
damage as one NON row rather than one grade-a row per damage type, so new damage is forecast per
element here:

- **New damage per element** (``new_element``): an element whose earlier record shows no damage
  (xROAD: only NON rows, or typed rows all graded a; Kanto: a code-98 row, or every key graded a)
  gets any damage at the next inspection (a key graded b-e). An element is (bridge, span, member
  code, element number); the span includes its division (Kanto's 径間分割番号; xROAD writes it
  in the span number, as 1-1). Rows without a damage type (xROAD's 不可視, Kanto's rows without a
  damage code) are not element rows, and rows graded outside a-e are ignored.
- **Worsening per key** (``worse``): as in v0, now also with climate.

Features, computed the same way on both sources from the earlier record: the member code; the
element's place in its member's grid and its four neighbours (how many had damage, the worst
severity); the member in the span (share of its elements with damage, the worst severity); the
bridge (share of elements with damage, count of keys graded d or e, number of elements); and,
for the ``*_climate`` models, the bridge's climate normals (``cgm_ml.datasets.climate``: Kanto
bridges from its table, xROAD bridges from their facility IDs, which are their coordinates).

Models, trained on every Kanto element of bridges whose earlier elements are found again (element
coverage >= 0.8) and applied to the sampled xROAD bridges' FY2019 records: ``table`` (rate per
member code, shrunk to the overall rate), ``record`` (gradient boosting on the features),
``record_climate`` (the same plus climate) and both recalibrated on Kanto (``*_recal``).
Written: ``registry.jsonl.gz`` (on the NAS) and ``manifest.json`` (counts and sha256s; names no
bridge), the manifest to be committed and pushed before FY2024 reports open. The build refuses to
run when the last fetch found FY2024 reports open. Scoring: ``cgm_ml.eval.registry_score``.
"""

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from cgm_ml.datasets.climate import normals_for
from cgm_ml.datasets.element_panel import NO_DAMAGE_ROW
from cgm_ml.datasets.inspection_pairs import severity
from cgm_ml.eval import registry as v0
from cgm_ml.eval.panel_forecast import (
    CLIMATE,
    EPS,
    INNER_FOLDS,
    N_BOOT,
    SMOOTH,
    _boost,
    _interval,
    _logit,
    _recalibrate,
    add_climate,
    element_parts,
    evaluate,
    heterogeneity,
    logistic_2p,
    outcome,
)
from cgm_ml.eval.statistics import cluster_weights

Array = NDArray[np.float64]
PANEL = v0.PANEL
NO_DAMAGE = PANEL.parent / "no_damage_elements.jsonl.gz"  # element_panel's no-damage step
ELEMENT_BRIDGES = PANEL.parent / "element_bridges.jsonl.gz"
COMPARE = (("record", "table"), ("record_climate", "record"), ("record_recal", "table"),
           ("record_climate_recal", "record_recal"))  # fmt: skip
NUMERIC = ("pos_a_rel", "pos_b_rel", "pos_a_edge", "pos_b_edge", "n_a", "n_b", "nb_found",
           "nb_damaged", "nb_worst", "ms_share", "ms_worst", "br_share", "br_severe",
           "br_elements")  # fmt: skip


# ---------------------------------------------------------------------------------- elements
def _element(bridge: str, span: str, member: str, element: str) -> tuple[str, str, str, str]:
    return (bridge, span, member, element)


def elements_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, ...], dict[str, Any]]:
    """Element -> {worst severity, clean, keys graded d/e} from typed and NON rows of one cycle."""
    out: dict[tuple[str, ...], dict[str, Any]] = {}
    for r in rows:
        if not r["member_code"] or not r["damage_type"]:
            continue
        key = _element(r["bridge"], r["span"], r["member_code"], r["element"])
        e = out.setdefault(key, {"worst": 0.0, "graded": False, "severe": 0, "non": False,
                                 "typed": False})  # fmt: skip
        if r["damage_type"] == v0.NO_DAMAGE_TYPE:
            e["graded"] = True
            e["non"] = True
            continue
        e["typed"] = True
        if r["grade"] is None:
            continue
        e["graded"] = True
        e["worst"] = max(e["worst"], severity(r["damage_type"], r["grade"]))
        if r["grade"] in ("d", "e"):  # per key, as the panel's rows are: repeated rows count once
            e.setdefault("severe_types", set()).add(r["damage_type"])
    for e in out.values():
        e["clean"] = e["graded"] and e["worst"] == 0.0
        e["severe"] = len(e.pop("severe_types", ()))
    return out


def _keep_bridges(element_bridges: Path, min_coverage: float) -> dict[str, dict[str, str]]:
    """Bridge -> its office, site unit and role, for bridges with a role whose earlier elements
    are found again in 2024 (not renumbered)."""
    with gzip.open(element_bridges, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {b["bridge"]: {"office": str(b.get("office") or ""), "unit": str(b.get("unit") or ""),
                          "role": str(b["role"])}
            for b in rows
            if b.get("role") and (b.get("element_coverage") or 0) >= min_coverage}  # fmt: skip


def kanto_elements(
    panel: Path,
    no_damage: Path = NO_DAMAGE,
    element_bridges: Path = ELEMENT_BRIDGES,
    min_coverage: float = v0.MIN_COVERAGE,
) -> list[dict[str, Any]]:
    """Kanto elements with their earlier state and, for clean ones, the outcome (any b-e later).

    The panel's rows are typed keys only, so the elements listed under code 98 come from
    ``element_panel``'s ``no-damage`` step: without them an element clean in both cycles would be
    missing and the outcome would be decided only for elements the later cycle typed."""
    keep = _keep_bridges(element_bridges, min_coverage)
    earlier: dict[tuple[str, ...], dict[str, Any]] = {}
    later: dict[tuple[str, ...], bool] = {}  # element listed in 2024 -> any damage graded b-e

    def state(key: tuple[str, ...]) -> dict[str, Any]:
        return earlier.setdefault(
            key, {"worst": 0.0, "graded": False, "severe": 0, "via98": False}
        )

    with gzip.open(panel, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["bridge"] not in keep:
                continue
            key = _element(row["bridge"], f"{row['span']}.{row['span_division']}",
                           str(row.get("member_code") or ""), str(row["element"]))  # fmt: skip
            kind = row.get("damage_type") or ""
            p, c = row.get("previous"), row.get("current")
            if p:
                e = state(key)
                g = v0._grade(p.get("grade"))
                if g is not None:
                    e["graded"] = True
                    e["worst"] = max(e["worst"], severity(kind, g))
                    e["severe"] += g in ("d", "e")
                    e["via98"] |= p.get("source") == NO_DAMAGE_ROW
            if c:
                g = v0._grade(c.get("grade"))
                if g is not None:
                    later[key] = later.get(key, False) or severity(kind, g) > 0
    with gzip.open(no_damage, "rt", encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["bridge"] not in keep:
                continue
            key = _element(row["bridge"], f"{row['span']}.{row['span_division']}",
                           str(row.get("member_code") or ""), str(row["element"]))  # fmt: skip
            if row["previous"]:
                e = state(key)
                e["graded"] = True
                e["via98"] = True
            if row["current"]:
                later[key] = later.get(key, False)
    out = []
    for key, e in earlier.items():
        clean = e["graded"] and e["worst"] == 0.0
        out.append({"bridge": key[0], **keep[key[0]], "span": key[1],
                    "member_code": key[2], "element": key[3], "worst": e["worst"],
                    "severe": e["severe"], "graded": e["graded"], "clean": clean,
                    "via98": e["via98"],
                    "y": int(later[key]) if clean and key in later else None})  # fmt: skip
    return out


TARGET_V0 = 2024  # the target year of v0 and v0.1 (their sample.json names no years)
MAX_CHECK_AGE_H = 72  # v1: the closed target list must have been seen within this many hours
LIST_CONTROL = 2025  # v1: a year whose list holds facilities, asked with every check of the target
V1_AREAS = frozenset(("北海道", "東北", "北陸", "中部", "近畿", "中国", "四国", "九州", "沖縄"))
FINAL_STATUSES = frozenset(("ok", "missing", "refused"))  # a form's answer that a rerun keeps
V1_PER_AREA, V1_ALL_LISTED = 300, "沖縄"  # section 6.1: 300 bridges a bureau, Okinawa every one
FACILITY_ID = re.compile(rb"\d{2}\.\d{3,},\s*\d{3}\.\d{3,}")  # a facility ID: latitude,longitude
V1_FORMS = ("0", "11", "12")
REPO_ROOT = Path(__file__).resolve().parents[4]
V1_EVIDENCE = {  # v1: files whose sha256 the manifest records (the fetch, the check, the plan)
    "fetch_script": "alg/scripts/s_20261130_xroad_registry_v1_fetch.py",
    "list_check": "gateways/xroad/list_check.py",
    "xroad_client": "gateways/xroad/client.py",
    "preregistration": "docs/research/2026-11-22_national_registry_preregistration.md",
}


def list_reply_count(body: bytes, year: int) -> int:
    """The facilities one kept ``/list/<year>`` reply holds, read with the rules of
    ``gateways.xroad.list_check.parse_list_reply`` (``resultset.is_error`` false, a whole-number
    count, a ``result`` list, the asked year as ``metadata.parameter.nendo``; this package does not
    depend on gateways, so change both together). Raise ``ValueError`` when it cannot be read."""
    data = json.loads(body)
    resultset = data.get("resultset") if isinstance(data, dict) else None
    metadata = data.get("metadata") if isinstance(data, dict) else None
    parameter = metadata.get("parameter") if isinstance(metadata, dict) else None
    count = resultset.get("count") if isinstance(resultset, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    nendo = parameter.get("nendo") if isinstance(parameter, dict) else None
    readable = (
        isinstance(resultset, dict)
        and resultset.get("is_error") is False
        and isinstance(count, int)
        and not isinstance(count, bool)
        and count >= 0
        and isinstance(result, list)
        and isinstance(nendo, int)
        and not isinstance(nendo, bool)
        and nendo == year
    )
    if not readable:
        msg = f"not a readable reply of the FY{year} list"
        raise ValueError(msg)
    return max(count, len(result))


def _kept_reply(folder: Path, name: str, year: int) -> tuple[str, int]:
    """A kept reply's sha256 and count; refuse when its name does not carry its sha256 or it cannot
    be read."""
    path = folder / name
    body = path.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if not path.stem.endswith(digest[:12]):
        msg = f"refused: {name} does not hold the reply its name says"
        raise SystemExit(msg)
    try:
        return digest, list_reply_count(body, year)
    except ValueError as error:
        msg = f"refused: {name} cannot be read ({error})"
        raise SystemExit(msg) from None


def shows_a_facility(body: bytes) -> bool:
    """Whether a reply that cannot be read strictly still shows a listed facility.

    That is a positive ``resultset.count`` (a number or a numeric string) or a non-empty ``result``.
    """
    try:
        data = json.loads(body)
    except ValueError:
        return False
    if not isinstance(data, dict):
        return False
    result = data.get("result")
    if isinstance(result, list) and result:
        return True
    resultset = data.get("resultset")
    count = resultset.get("count") if isinstance(resultset, dict) else None
    if isinstance(count, bool) or not isinstance(count, int | float | str):
        return False
    try:
        return float(count) > 0
    except ValueError:
        return False


def verify_list_checks(folder: Path, sample: Mapping[str, Any], target: int) -> dict[str, Any]:
    """v1: check every kept reply of the target year's list before a deposit.

    Each reply (``list_checks/<target>_*.json``, one per check since the first) must read as
    empty, or, when it cannot be read strictly, show no facility (such replies are listed). The
    last check's target and control replies must be among the kept files and readable, and the
    control year's list must hold facilities. A list once found holding a facility therefore stops
    every later deposit, whatever the last check said.
    """
    replies, unreadable = [], []
    for path in sorted(folder.glob(f"{target}_*.json")):
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if not path.stem.endswith(digest[:12]):
            msg = f"refused: {path.name} does not hold the reply its name says"
            raise SystemExit(msg)
        if FACILITY_ID.search(body):  # wherever it sits, readable or not
            msg = f"refused: {path.name} holds a facility ID"
            raise SystemExit(msg)
        try:
            count = list_reply_count(body, target)
        except ValueError:
            if shows_a_facility(body):
                msg = f"refused: {path.name} cannot be read strictly but shows a listed facility"
                raise SystemExit(msg) from None
            unreadable.append({"file": path.name, "sha256": digest})
            continue
        if count != 0:
            msg = f"refused: {path.name} lists {count} facilities of FY{target}"
            raise SystemExit(msg)
        replies.append({"file": path.name, "sha256": digest, "count": count})
    last = sample.get("list_check_replies") or {}
    if not replies or str(target) not in last or str(LIST_CONTROL) not in last:
        msg = f"refused: no kept reply of the last FY{target} list check and its FY{LIST_CONTROL} control"
        raise SystemExit(msg)
    for year in (target, LIST_CONTROL):
        digest, count = _kept_reply(folder, last[str(year)]["file"], year)
        if digest != last[str(year)]["sha256"]:
            msg = f"refused: the last check's FY{year} reply is not the kept file"
            raise SystemExit(msg)
        if year == LIST_CONTROL and count == 0:
            msg = f"refused: the FY{LIST_CONTROL} control list read as empty at the last check"
            raise SystemExit(msg)
    return {
        "count": 0,
        "replies": replies,
        "unreadable": unreadable,
        "last_check": dict(last),
        "checked_at": sample.get("target_list_checked_at"),
    }


def fetch_complete(sample: Mapping[str, Any]) -> None:
    """v1: refuse unless the fetch covered the nine bureaus and every chosen bridge has a final
    answer (ok, missing or refused) for each form; an ``error N`` is retried by a rerun."""
    areas = sample.get("areas") or {}
    if set(areas) != V1_AREAS:
        msg = f"refused: the fetch covers {sorted(areas)}, not the nine bureaus outside Kanto"
        raise SystemExit(msg)
    open_answers = [
        (area, fid, form)
        for area, a in areas.items()
        for fid in a.get("chosen", [])
        for form in V1_FORMS
        if a.get("status", {}).get(fid, {}).get(form) not in FINAL_STATUSES
    ]
    if open_answers:
        msg = f"refused: {len(open_answers)} chosen forms have no final answer (first: {open_answers[0]})"
        raise SystemExit(msg)
    sizes = {area: len(a.get("chosen", [])) for area, a in areas.items()}
    off = {area: n for area, n in sizes.items()
           if (n == 0 if area == V1_ALL_LISTED else n != V1_PER_AREA)}  # fmt: skip
    if off:
        msg = (f"refused: chosen bridges per bureau {off}; section 6.1 takes {V1_PER_AREA} a bureau "
               f"and every listed one in {V1_ALL_LISTED} (an empty list page would drop a bureau)")  # fmt: skip
        raise SystemExit(msg)


def xroad_elements(cache: Path, fid: str, year: int = v0.EARLIER) -> list[dict[str, Any]]:
    out = []
    for key, e in elements_from_rows(v0.xroad_raw_rows(cache, fid, year)).items():
        out.append({"bridge": key[0], "span": key[1], "member_code": key[2], "element": key[3],
                    "worst": e["worst"], "severe": e["severe"], "graded": e["graded"],
                    "clean": e["clean"], "via98": e["non"]})  # fmt: skip
    return out


def add_element_features(elements: Sequence[dict[str, Any]]) -> None:
    """Place, neighbours, member in span and bridge features of each element (earlier cycle)."""
    grid: dict[tuple[str, ...], dict[tuple[int, int], float]] = defaultdict(dict)
    member: dict[tuple[str, ...], list[float]] = defaultdict(list)
    bridge: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for e in elements:
        if not e.get("graded", True):  # an element without a grade says nothing about damage
            continue
        member[(e["bridge"], e["span"], e["member_code"])].append(e["worst"])
        bridge[e["bridge"]].append((e["worst"], e["severe"]))
        parts = element_parts(e["element"])
        if parts:
            grid[(e["bridge"], e["span"], e["member_code"])][parts] = e["worst"]
    bounds = {}
    for g, cells in grid.items():
        a = [p[0] for p in cells]
        b = [p[1] for p in cells]
        bounds[g] = (min(a), max(a), min(b), max(b), len(set(a)), len(set(b)))
    for e in elements:
        g = (e["bridge"], e["span"], e["member_code"])
        ms, br = member.get(g, []), bridge.get(e["bridge"], [])
        f = {"ms_share": sum(w > 0 for w in ms) / len(ms) if ms else math.nan,
             "ms_worst": max(ms, default=math.nan),
             "br_share": sum(w > 0 for w, _ in br) / len(br) if br else math.nan,
             "br_severe": float(sum(s for _, s in br)), "br_elements": float(len(br))}  # fmt: skip
        parts = element_parts(e["element"])
        if parts is None or g not in bounds:
            f.update(dict.fromkeys(NUMERIC[:9], math.nan))
        else:
            a0, a1, b0, b1, na, nb = bounds[g]
            a, b = parts
            near = [
                grid[g][q]
                for q in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1))
                if q in grid[g]
            ]
            f.update({"pos_a_rel": (a - a0) / (a1 - a0) if a1 > a0 else 0.5,
                      "pos_b_rel": (b - b0) / (b1 - b0) if b1 > b0 else 0.5,
                      "pos_a_edge": float(a in (a0, a1)), "pos_b_edge": float(b in (b0, b1)),
                      "n_a": float(na), "n_b": float(nb), "nb_found": float(len(near)),
                      "nb_damaged": float(sum(w > 0 for w in near)),
                      "nb_worst": max(near, default=0.0)})  # fmt: skip
        e["features"] = f


def climate_columns(rows: Sequence[Mapping[str, Any]]) -> Array:
    """The bridge's climate normals per row (NaN where the bridge or the value is missing)."""
    num = lambda v: float(v) if isinstance(v, int | float) else math.nan  # noqa: E731
    return np.array([[num((r.get("climate") or {}).get(k)) for k in CLIMATE] for r in rows],
                    dtype=float).reshape(len(rows), len(CLIMATE))  # fmt: skip


def _design(rows: Sequence[Mapping[str, Any]], climate: bool) -> tuple[NDArray[Any], Array]:
    cats = np.array([[r["member_code"]] for r in rows], dtype=object)
    nums = np.array([[r["features"][k] for k in NUMERIC] for r in rows], dtype=float)
    return cats, np.hstack([nums, climate_columns(rows)]) if climate else nums


class MemberTable:
    def fit(self, rows: Sequence[Mapping[str, Any]], y: NDArray[np.int64]) -> "MemberTable":
        self.overall = float(y.mean())
        self.rate: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for r, yi in zip(rows, y, strict=True):
            self.rate[r["member_code"]][0] += yi
            self.rate[r["member_code"]][1] += 1
        return self

    def predict(self, rows: Sequence[Mapping[str, Any]]) -> Array:
        out = np.empty(len(rows))
        for i, r in enumerate(rows):
            hit, n = self.rate.get(r["member_code"], (0.0, 0.0))
            out[i] = (hit + SMOOTH * self.overall) / (n + SMOOTH)
        return np.clip(out, EPS, 1 - EPS)


def forecast_elements(train: Sequence[Mapping[str, Any]], target: Sequence[Mapping[str, Any]],
                      seed: int = 0, inner: int = INNER_FOLDS) -> dict[str, Array]:  # fmt: skip
    """``table``, ``record`` and ``record_climate`` trained on ``train``'s elements with an outcome,
    and each boosted model recalibrated (``*_recal``: a logistic fit of the outcome on its logit,
    from out-of-bridge predictions in ``inner`` folds of ``train``; left out if the fit fails)."""
    part = [r for r in train if r["y"] is not None]
    y = np.array([r["y"] for r in part], dtype=np.int64)
    groups = np.array([r["bridge"] for r in part])
    out = {"table": MemberTable().fit(part, y).predict(target)}
    for name, climate in (("record", False), ("record_climate", True)):
        ct, nt = _design(part, climate)
        cx, nx = _design(target, climate)
        out[name] = _boost(ct, nt, y, cx, nx, seed)
        q = np.full(len(part), np.nan)
        splitter = StratifiedGroupKFold(n_splits=inner, shuffle=True, random_state=seed + 1)
        for itr, ite in splitter.split(np.zeros(len(part)), y, groups):
            q[ite] = _boost(ct[itr], nt[itr], y[itr], ct[ite], nt[ite], seed)
        a, b = logistic_2p(_logit(q), y)
        if math.isfinite(a) and math.isfinite(b):
            out[name + "_recal"] = _recalibrate(out[name], a, b)
    return out


def _attach_climate(
    rows: Sequence[dict[str, Any]], table: Mapping[str, Mapping[str, Any]]
) -> None:
    for r in rows:
        if r["bridge"] in table:
            r["climate"] = table[r["bridge"]]


def with_climate(rows: Sequence[Mapping[str, Any]]) -> int:
    """Rows whose bridge has at least one climate normal (a mesh missing from the data gives
    none, and the climate models then see missing values)."""
    return sum(any(v is not None for v in (r.get("climate") or {}).values()) for r in rows)


def xroad_climate(fids: Sequence[str], cache: Path) -> dict[str, dict[str, Any]]:
    points = []
    for fid in fids:
        try:
            lat, lon = (float(x) for x in fid.split(","))
        except ValueError:
            continue
        points.append((fid, lat, lon))
    return normals_for(points, cache)


def cross_validate_elements(rows: Sequence[Mapping[str, Any]], k: int = 5, seed: int = 0,
                            group: str = "bridge",
                            ) -> tuple[list[Mapping[str, Any]], NDArray[np.int64], dict[str, Array]]:  # fmt: skip
    """Out-of-fold forecasts of new damage for the Kanto elements with an outcome, in folds of
    whole ``group``s (bridges, or offices: then a bridge's climate cannot point to neighbouring
    bridges of its own office in the training folds)."""
    part = [r for r in rows if r["y"] is not None]
    y = np.array([r["y"] for r in part], dtype=np.int64)
    groups = np.array([str(r[group]) for r in part])
    preds: dict[str, Array] = {}
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(part)), y, groups):
        fold = forecast_elements([part[i] for i in train], [part[i] for i in test], seed)
        for m, v in fold.items():
            preds.setdefault(m, np.full(len(part), np.nan))[test] = v
    return part, y, preds


def within_auroc(y: NDArray[np.int64], p: Array, strata: NDArray[Any]) -> float:
    """AUROC over the pairs (one with the outcome, one without) from the same stratum: each
    stratum's AUROC weighted by its number of such pairs."""
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        pos = int(y[m].sum())
        neg = int(m.sum()) - pos
        if pos and neg:
            num += float(roc_auc_score(y[m], p[m])) * pos * neg
            den += pos * neg
    return num / den if den else math.nan


def within_strata(rows: Sequence[Mapping[str, Any]], y: NDArray[np.int64],
                  preds: Mapping[str, Array], strata_key: str, n_boot: int, seed: int,
                  pair: tuple[str, str] = ("record_climate", "record")) -> dict[str, Any]:  # fmt: skip
    """``within_auroc`` per model and the paired difference ``pair[0] - pair[1]``, with 95%
    intervals from resampling bridges within each stratum."""
    strata = np.array([str(r[strata_key]) for r in rows])
    bridges = sorted({(str(r[strata_key]), r["bridge"]) for r in rows})
    index = {b: i for i, b in enumerate(bridges)}
    cluster = np.array([index[(str(r[strata_key]), r["bridge"])] for r in rows])
    weights = np.zeros((n_boot, len(bridges)), dtype=np.int64)
    for j, s in enumerate(sorted({b[0] for b in bridges})):
        cols = [index[b] for b in bridges if b[0] == s]
        weights[:, cols] = cluster_weights(len(cols), n_boot, seed + j)
    models = [m for m in pair if m in preds]
    draws: dict[str, list[float]] = {m: [] for m in models}
    for w in weights:
        idx = np.repeat(np.arange(len(rows)), w[cluster])
        for m in models:
            draws[m].append(within_auroc(y[idx], preds[m][idx], strata[idx]))
    point = {m: within_auroc(y, preds[m], strata) for m in models}
    out: dict[str, Any] = {"strata": strata_key, "n_strata": len(set(strata)),
                           "models": {m: _interval(point[m], draws[m]) for m in models}}  # fmt: skip
    if len(models) == 2:  # noqa: PLR2004
        a, b = pair
        out["difference"] = {"name": f"{a}_minus_{b}",
                             **_interval(point[a] - point[b], np.subtract(draws[a], draws[b]))}  # fmt: skip
    return out


def _sites(args: argparse.Namespace) -> None:
    """Exploration on fit bridges only: how much recorded new damage per element varies between
    sites (and bridges) of one office beyond what each model predicts, from out-of-unit
    forecasts (``panel_forecast.heterogeneity``; the withdrawn S7-H2, rebuilt per element)."""
    rows = [r for r in kanto_elements(args.panel, args.no_damage, args.element_bridges)
            if r["role"] == "fit"]  # fmt: skip
    add_element_features(rows)
    add_climate(rows, args.climate_kanto)
    part, y, preds = cross_validate_elements(rows, args.k, args.seed, group="unit")
    offsets = [m for m in ("table", "record_recal", "record_climate_recal") if m in preds]
    by_bridge = [{**r, "unit": r["bridge"]} for r in part]
    result: dict[str, Any] = {
        "role": "fit", "folds_by": "unit", "n": len(part), "events": int(y.sum()),
        "units": len({r["unit"] for r in part}), "bridges": len({r["bridge"] for r in part}),
        "offices": len({r["office"] for r in part}),
        "metrics": evaluate(part, y, preds, n_boot=args.n_boot, seed=args.seed, group="unit",
                            compare=COMPARE),
        "sites": {m: heterogeneity(part, y, preds[m]) for m in offsets},
        "bridges_as_units": {m: heterogeneity(by_bridge, y, preds[m]) for m in offsets},
        "sha256": {"panel": v0.sha256(args.panel), "no_damage": v0.sha256(args.no_damage),
                   "element_bridges": v0.sha256(args.element_bridges),
                   "module": v0.sha256(Path(__file__))},
    }  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n", "events", "units", "bridges", "offices", "sites",
                                             "bridges_as_units")}, ensure_ascii=False, indent=1))  # fmt: skip


def agreement(registry: Path, previous: Sequence[Path]) -> dict[str, Any]:
    """For each earlier deposit: how many of its forecasts this registry holds again and the
    largest difference per model (0 when the code and the training are unchanged)."""

    def load(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return {(r["outcome"], r["key_hash"]): r for r in map(json.loads, f)}

    mine = load(registry)
    out: dict[str, Any] = {}
    for path in previous:
        old = load(path)
        common = [k for k in old if k in mine]
        diff: dict[str, float] = {}
        for k in common:
            for m, v in old[k].items():
                if m.startswith("p_") and m in mine[k]:
                    name = m.removeprefix("p_")
                    diff[name] = max(diff.get(name, 0.0), abs(mine[k][m] - v))
        out[path.parent.name] = {"forecasts": len(old), "held_again": len(common),
                                 "max_abs_difference": diff}  # fmt: skip
    return out


def national_training(
    cache: Path, scored: Path, climate: Mapping[str, Mapping[str, Any]], year: int = v0.EARLIER
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Training rows from the scored national registry (``registry_score``'s rows file): the
    deposited bridges' FY2019 elements and typed keys with the forecasts' features and climate,
    each with its FY2024 outcome ``y`` where the scoring decided one, and the Kanto-trained
    forecasts deposited for it (``kanto``: ``p_<model>``)."""
    y_new: dict[tuple[str, ...], int] = {}
    y_worse: dict[str, int] = {}
    kanto_new: dict[tuple[str, ...], dict[str, float]] = {}
    kanto_worse: dict[str, dict[str, float]] = {}
    bridges: set[str] = set()
    area_of: dict[str, str] = {}
    with gzip.open(scored, "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            bridges.add(r["bridge"])
            area_of[r["bridge"]] = str(r.get("area"))
            p = {k: float(v) for k, v in r.items() if k.startswith("p_")}
            if r["outcome"] == "new_element":
                key = (r["bridge"], r["span"], r["member_code"], r["element"])
                y_new[key], kanto_new[key] = int(r["y"]), p
            else:
                y_worse[r["key_hash"]], kanto_worse[r["key_hash"]] = int(r["y"]), p
    fids = sorted(bridges)
    elements = [e for fid in fids for e in xroad_elements(cache, fid, year)]
    add_element_features(elements)
    _attach_climate(elements, climate)
    for e in elements:
        key = (e["bridge"], e["span"], e["member_code"], e["element"])
        e["y"] = y_new.get(key) if e["clean"] else None
        e["kanto"] = kanto_new.get(key)
        e["area"] = area_of[e["bridge"]]
    keys = [r for fid in fids for r in v0.xroad_rows(cache, fid, year)]
    v0.add_features(keys)
    _attach_climate(keys, climate)
    for r in keys:
        h = v0.key_hash(r)
        r["y"] = {"new": None, "worse": y_worse.get(h)}
        r["kanto"] = kanto_worse.get(h)
        r["area"] = area_of[r["bridge"]]
    counts = {"bridges": len(fids), "scored_new_element": len(y_new), "scored_worse": len(y_worse),
              "elements_with_outcome": sum(e["y"] is not None for e in elements),
              "keys_with_outcome": sum(r["y"]["worse"] is not None for r in keys),
              "with_climate": {"elements": with_climate(elements), "keys": with_climate(keys)}}  # fmt: skip
    return elements, keys, counts


def forecast_worse(train: Sequence[Mapping[str, Any]], target: Sequence[Mapping[str, Any]],
                   seed: int = 0) -> dict[str, Array]:  # fmt: skip
    """Worsening's ``table`` and ``record`` (``registry.forecast``) and ``record_climate`` (the
    same features plus climate), trained on ``train``'s keys with an outcome."""
    out = v0.forecast(train, target, "worse", seed)
    part = [r for r in train if r["y"]["worse"] is not None]
    y = np.array([r["y"]["worse"] for r in part], dtype=np.int64)
    ct, nt = v0.design(part)
    cx, nx = v0.design(target)
    out["record_climate"] = _boost(ct, np.hstack([nt, climate_columns(part)]), y, cx,
                                   np.hstack([nx, climate_columns(target)]), seed)  # fmt: skip
    return out


NATIONAL_COMPARE = (("table_national", "table"), ("record_national", "record"),
                    ("record_climate_national", "record_climate"),
                    ("record_climate_national", "record"),
                    ("record_climate_national", "record_national"))  # fmt: skip
WITHIN_AREA_PAIRS = (("record_climate_national", "record_climate"),
                     ("record_climate_national", "record"), ("record_national", "record"),
                     ("record_climate_national", "record_national"))  # fmt: skip


def _out_of_fold(part: Sequence[Mapping[str, Any]], y: NDArray[np.int64], fit: Any, k: int,
                 seed: int) -> dict[str, Array]:  # fmt: skip
    """National-trained forecasts of ``part`` from folds of whole bridges."""
    groups = np.array([str(r["bridge"]) for r in part])
    preds: dict[str, Array] = {}
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(part)), y, groups):
        fold = fit([part[i] for i in train], [part[i] for i in test], seed)
        for m, v in fold.items():
            preds.setdefault(f"{m}_national", np.full(len(part), np.nan))[test] = v
    return preds


def _cv_national(args: argparse.Namespace) -> None:
    """Exploration for the registry v1: on the scored national registry (FY2019 -> FY2024), do
    forecasts trained on other deposited bridges beat the deposited Kanto-trained ones? Folds of
    whole bridges; each national-trained model against the Kanto-trained model of the same kind on
    the same held-out rows (paired bridge bootstrap)."""
    with gzip.open(args.scored, "rt", encoding="utf-8") as f:
        fids = sorted({json.loads(line)["bridge"] for line in f})
    climate = xroad_climate(fids, args.climate_cache)
    elements, keys, counts = national_training(args.cache, args.scored, climate)
    # worsening's Kanto-trained models as v1's build trains them (every earlier key in the
    # features); the deposited v0.1 forecasts are kept as *_v01 for comparison
    kanto_k = v0.kanto_rows(args.panel, all_keys=True)
    v0.add_features(kanto_k)
    add_climate(kanto_k, args.climate_kanto)
    result: dict[str, Any] = {"counts": counts, "k": args.k}
    for name, rows, result_of, fit in (
        ("new_element", elements, lambda r: r["y"], forecast_elements),
        ("worse", keys, lambda r: r["y"]["worse"], forecast_worse),
    ):
        part = [r for r in rows if result_of(r) is not None and r["kanto"]]
        y = np.array([result_of(r) for r in part], dtype=np.int64)
        preds = _out_of_fold(part, y, fit, args.k, args.seed)
        deposited = {m: np.array([r["kanto"][f"p_{m}"] for r in part], dtype=float)
                     for m in ("table", "record", "record_climate")}  # fmt: skip
        if name == "worse":
            preds.update(forecast_worse(kanto_k, part, args.seed))
            preds.update({f"{m}_v01": v for m, v in deposited.items()})
        else:
            preds.update(deposited)  # new damage: v1's build trains the Kanto models as v0.1 did
        result[name] = evaluate(part, y, preds, n_boot=args.n_boot, seed=args.seed,
                                group="bridge", compare=NATIONAL_COMPARE)  # fmt: skip
        result[name]["within_area"] = {
            f"{a}_minus_{b}": within_strata(part, y, preds, "area", args.n_boot, args.seed,
                                            pair=(a, b))
            for a, b in WITHIN_AREA_PAIRS
        }  # fmt: skip
        result[name]["by_area"] = {
            area: evaluate([part[i] for i in idx], y[idx], {m: p[idx] for m, p in preds.items()},
                           n_boot=args.n_boot, seed=args.seed, group="bridge",
                           compare=NATIONAL_COMPARE)
            for area in sorted({str(r["area"]) for r in part if r.get("area")})
            if (idx := np.array([i for i, r in enumerate(part) if r.get("area") == area])).size
        }  # fmt: skip
    result["sha256"] = {"scored": v0.sha256(args.scored), "module": v0.sha256(Path(__file__))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summary = {"counts": counts,
               **{n: {"pooled": result[n]["differences"],
                      "within_area": {k: v.get("difference") for k, v in result[n]["within_area"].items()}}
                  for n in ("new_element", "worse")}}  # fmt: skip
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def _cv(args: argparse.Namespace) -> None:
    rows = kanto_elements(args.panel, args.no_damage, args.element_bridges)
    add_element_features(rows)
    matched = add_climate(rows, args.climate_kanto)
    part, y, preds = cross_validate_elements(rows, args.k, args.seed, args.group_by)
    result = evaluate(part, y, preds, n_boot=args.n_boot, seed=args.seed, group="bridge",
                      compare=COMPARE)  # fmt: skip
    result["folds_by"] = args.group_by
    result["within_office"] = within_strata(part, y, preds, "office", args.n_boot, args.seed)
    result["climate_matched"] = matched
    result["with_climate"] = with_climate(rows)
    result["sha256"] = {"panel": v0.sha256(args.panel), "no_damage": v0.sha256(args.no_damage),
                        "element_bridges": v0.sha256(args.element_bridges),
                        "module": v0.sha256(Path(__file__))}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


def _share(part: Sequence[Mapping[str, Any]], total: int) -> float | None:
    return round(len(part) / total, 4) if total else None


def describe_elements(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How elements are recorded: graded, clean (and whether through a no-damage row), and for
    clean ones with an outcome, its rate and how much of it sits on the largest bridges."""
    graded = [e for e in rows if e["graded"]]
    clean = [e for e in graded if e["clean"]]
    per_bridge: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for e in graded:
        per_bridge[e["bridge"]][0] += 1
        per_bridge[e["bridge"]][1] += e["clean"]
    shares = sorted(c / n for n, c in per_bridge.values())
    out: dict[str, Any] = {
        "elements": len(rows), "graded": len(graded), "clean": len(clean),
        "clean_share": _share(clean, len(graded)),
        "clean_through_no_damage_row": sum(e["via98"] for e in clean),
        "bridges": len(per_bridge),
        "bridge_clean_share_quantiles": {str(q): round(shares[round(q * (len(shares) - 1))], 4)
                                         for q in (0.1, 0.5, 0.9)} if shares else None,
    }  # fmt: skip
    told = [e for e in clean if e.get("y") is not None]
    if told:
        top = Counter(e["bridge"] for e in told).most_common(10)
        out["clean_with_outcome"] = len(told)
        out["outcome_rate"] = round(sum(e["y"] for e in told) / len(told), 4)
        out["outcome_rate_by_route"] = {
            name: {"n": len(part), "rate": round(sum(e["y"] for e in part) / len(part), 4)}
            for name, part in (("no_damage_row", [e for e in told if e["via98"]]),
                               ("typed_rows_all_a", [e for e in told if not e["via98"]])) if part
        }  # fmt: skip
        out["top10_bridges_share_of_outcomes"] = round(sum(c for _, c in top) / len(told), 4)
    return out


def describe_new_keys(panel: Path, min_coverage: float = v0.MIN_COVERAGE) -> dict[str, Any]:
    """S7's key-level new damage (graded a, then b-e) by where each grade came from: a typed row
    or the element's no-damage row (code 98) standing in for the type."""
    cells: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with gzip.open(panel, "rt", encoding="utf-8") as f:
        for row in map(json.loads, f):
            cov = row.get("key_coverage")
            if not row.get("role") or cov is None or cov < min_coverage:
                continue
            y = outcome(row, "new")
            if y is None:
                continue
            name = f"{row['previous']['source']}->{row['current']['source']}"
            cells[name][0] += 1
            cells[name][1] += y
    events = sum(c[1] for c in cells.values())
    return {"keys": sum(c[0] for c in cells.values()), "events": events,
            "by_source": {k: {"n": n, "events": e, "rate": round(e / n, 4),
                              "share_of_events": round(e / events, 4) if events else None}
                          for k, (n, e) in sorted(cells.items())}}  # fmt: skip


def _describe(args: argparse.Namespace) -> None:
    result: dict[str, Any] = {
        "kanto_elements": describe_elements(
            kanto_elements(args.panel, args.no_damage, args.element_bridges)
        ),
        "kanto_new_keys_s7": describe_new_keys(args.panel),
    }
    if args.cache and args.sample:
        sample = json.loads(args.sample.read_text(encoding="utf-8"))
        fids = [fid for a in sample["areas"].values() for fid, st in a["status"].items()
                if st.get("11") == "ok" and st.get("12") == "ok"]  # fmt: skip
        result["xroad_elements"] = describe_elements(
            [e for fid in fids for e in xroad_elements(args.cache, fid)]
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


def blind_years(sample: Mapping[str, Any]) -> tuple[int, int]:
    """The (earlier, target) years of a fetch, refusing a target year that was open at the last
    fetch: FY2024 (v0, v0.1) needs its reports closed, a later target (v1: FY2026) a list with no
    facility on it, counted by the fetch (``target_list_count`` 0; the list endpoint accepts a
    year before it lists any bridge, so acceptance alone is not enough: pre-registration change
    log, 2026-12-04)."""
    earlier = int(sample.get("earlier_year", v0.EARLIER))
    target = int(sample.get("target_year", TARGET_V0))
    count = sample.get("target_list_count")
    if target == TARGET_V0:
        if sample.get("fy2024_reports_open") is not False:
            raise SystemExit("the last fetch did not find FY2024 reports closed: a forecast made "
                             "now would not be blind, so no deposit is built")  # fmt: skip
    elif (
        sample.get("target_list_open") is not False
        or not isinstance(count, int)
        or isinstance(count, bool)
        or count != 0
    ):
        msg = (
            f"the last fetch did not count an empty FY{target} list (count {count!r}): a "
            "forecast made now would not be blind, so no deposit is built"
        )
        raise SystemExit(msg)
    else:  # the closed list must have been seen lately (the fetch's --check-only asks again)
        checked = sample.get("target_list_checked_at")
        age = (
            (datetime.now(UTC) - datetime.fromisoformat(checked)).total_seconds() / 3600
            if checked
            else None
        )
        if age is None or age > MAX_CHECK_AGE_H:
            msg = (
                f"the FY{target} list was last found closed {checked or 'never'}, more than "
                f"{MAX_CHECK_AGE_H} hours ago: ask again (the fetch's --check-only) before a deposit"
            )
            raise SystemExit(msg)
    return earlier, target


NEAR_M = (
    100.0  # v1: bridges this close to a training bridge are reported (twins, re-surveyed points)
)


def _cohort_bridges(path: Path) -> list[str]:
    """Facility IDs of another cohort's selection (``{"areas": {area: {"chosen": [...]}}}``)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [f for a in data.get("areas", {}).values() for f in a.get("chosen", [])]


def near_pairs(fids: Sequence[str], others: Sequence[str], metres: float) -> int:
    """How many of ``fids`` lie within ``metres`` of one of ``others`` (facility IDs are
    coordinates)."""

    def point(fid: str) -> tuple[float, float] | None:
        try:
            lat, lon = (float(x) for x in fid.split(","))
        except ValueError:
            return None
        return lat, lon

    pts = [q for q in map(point, others) if q is not None]
    if not pts:
        return 0
    arr = np.radians(np.array(pts))
    hits = 0
    for fid in fids:
        q = point(fid)
        if q is None:
            continue
        lat, lon = np.radians(q)
        a = (np.sin((arr[:, 0] - lat) / 2) ** 2
             + np.cos(lat) * np.cos(arr[:, 0]) * np.sin((arr[:, 1] - lon) / 2) ** 2)  # fmt: skip
        hits += bool((2 * 6_371_000 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))).min() <= metres)
    return hits


UV_LOCK = Path(__file__).resolve().parents[3] / "uv.lock"  # ml/uv.lock: the libraries' versions


def listed(cache: Path, year: int) -> set[str]:
    """Facility IDs in the cached year lists of ``year`` (every page that was fetched)."""
    out: set[str] = set()
    for page in (cache / "list" / str(year)).glob("*.json"):
        out.update(
            str(f) for f in json.loads(page.read_text(encoding="utf-8")).get("result") or []
        )
    return out


def _folder_sha256(folder: Path, pattern: str) -> str:
    """One sha256 over the sha256 of every file matching ``pattern``, by name."""
    h = hashlib.sha256()
    for f in sorted(folder.glob(pattern)):
        h.update(f"{f.name}:{v0.sha256(f)}\n".encode())
    return h.hexdigest()


def _build(args: argparse.Namespace) -> None:  # noqa: PLR0915
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    earlier, target = blind_years(sample)
    fids, area_of = [], {}
    for area, a in sample["areas"].items():
        for fid, s in a["status"].items():
            if s.get("11") == "ok" and s.get("12") == "ok":
                fids.append(fid)
                area_of[fid] = area
    v1 = target != TARGET_V0
    list_checks: dict[str, Any] | None = None
    evidence: dict[str, Path] = {}
    if v1:  # v1 (section 6.1): the pins are required, and the fetch must have completed
        missing = [flag for flag, value in (("--kanto-reference", args.kanto_reference),
                                            ("--national-scored", args.national_scored),
                                            ("--national-scored-sha256", args.national_scored_sha256))
                   if not value]  # fmt: skip
        if missing:
            msg = f"refused: a deposit for FY{target} needs {', '.join(missing)}"
            raise SystemExit(msg)
        if sample.get("stopped") is not None:
            msg = f"refused: the last fetch did not complete ({sample['stopped']})"
            raise SystemExit(msg)
        fetch_complete(sample)
        list_checks = verify_list_checks(args.list_checks or args.sample.parent / "list_checks",
                                         sample, target)  # fmt: skip
        evidence = {name: REPO_ROOT / rel for name, rel in V1_EVIDENCE.items()}
        absent = [str(p) for p in evidence.values() if not p.is_file()]
        if absent:
            msg = (
                f"refused: a v1 deposit records the sha256 of {', '.join(absent)}, which is absent"
            )
            raise SystemExit(msg)
    if args.kanto_reference is not None:  # v1: the Kanto inputs must be those v0.1b used
        ref = json.loads(args.kanto_reference.read_text(encoding="utf-8"))["sha256"]
        for name, path in (("panel", args.panel), ("no_damage", args.no_damage),
                           ("element_bridges", args.element_bridges)):  # fmt: skip
            if v0.sha256(path) != ref[name]:
                msg = f"refused: {path} is not the {name} of {args.kanto_reference}"
                raise SystemExit(msg)
    overlaps = {str(p): len(set(fids) & set(_cohort_bridges(p))) for p in args.report_overlap}
    climate_x = xroad_climate(fids, args.climate_cache)
    # new damage per element
    train_e = kanto_elements(args.panel, args.no_damage, args.element_bridges)
    target_e = [e for fid in fids for e in xroad_elements(args.cache, fid, earlier)]
    add_element_features(train_e)
    add_element_features(target_e)
    add_climate(train_e, args.climate_kanto)
    _attach_climate(target_e, climate_x)
    hits = {"kanto_elements": with_climate(train_e), "xroad_elements": with_climate(target_e)}
    clean = [e for e in target_e if e["clean"]]
    p_new = forecast_elements(train_e, clean, args.seed)
    # worsening per key, now with climate
    # v1: every earlier Kanto key takes part in the features (v0 and v0.1 kept the keys found in
    # both cycles, which leaks the later record into the features; registry.kanto_rows)
    train_k = v0.kanto_rows(args.panel, all_keys=target != TARGET_V0)
    target_k = [r for fid in fids for r in v0.xroad_rows(args.cache, fid, earlier)]
    v0.add_features(train_k)
    v0.add_features(target_k)
    add_climate(train_k, args.climate_kanto)
    _attach_climate(target_k, climate_x)
    hits["kanto_keys"], hits["xroad_keys"] = with_climate(train_k), with_climate(target_k)
    worse_rows = [r for r in target_k if v0.takes_part(r, "worse")]
    p_worse = v0.forecast(train_k, worse_rows, "worse", args.seed)
    part = [r for r in train_k if r["y"]["worse"] is not None]
    y = np.array([r["y"]["worse"] for r in part], dtype=np.int64)
    ct, nt = v0.design(part)
    cx, nx = v0.design(worse_rows)
    p_worse["record_climate"] = _boost(ct, np.hstack([nt, climate_columns(part)]), y, cx,
                                       np.hstack([nx, climate_columns(worse_rows)]), args.seed)  # fmt: skip
    national: dict[str, Any] = {}
    if args.national_scored is not None:  # v1: also trained on the scored national registry
        with gzip.open(args.national_scored, "rt", encoding="utf-8") as f:
            trained_on = sorted({json.loads(line)["bridge"] for line in f})
        both = set(trained_on) & set(fids)
        if both:
            msg = f"refused: {len(both)} bridges would be both trained on and forecast"
            raise SystemExit(msg)
        digest = v0.sha256(args.national_scored)
        if args.national_scored_sha256 and digest != args.national_scored_sha256:
            msg = f"refused: {args.national_scored} is not the scored registry {args.national_scored_sha256}"
            raise SystemExit(msg)
        climate_n = xroad_climate(trained_on, args.climate_cache)
        train_e_n, train_k_n, national = national_training(
            args.cache, args.national_scored, climate_n
        )
        if (national["elements_with_outcome"], national["keys_with_outcome"]) != (
            national["scored_new_element"],
            national["scored_worse"],
        ):  # a bridge's earlier forms missing from the cache would shrink the training silently
            msg = f"refused: not every scored forecast found its earlier record: {national}"
            raise SystemExit(msg)
        national["near_trained"] = near_pairs(fids, trained_on, NEAR_M)
        for m, v in forecast_elements(train_e_n, clean, args.seed).items():
            p_new[f"{m}_national"] = v
        for m, v in forecast_worse(train_k_n, worse_rows, args.seed).items():
            p_worse[f"{m}_national"] = v
        national["scored_sha256"] = digest
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "registry.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, e in enumerate(clean):
            key = "|".join([e["bridge"], e["span"], e["member_code"], e["element"]])
            f.write(json.dumps({"outcome": "new_element", "area": area_of[e["bridge"]],
                                "bridge": e["bridge"], "span": e["span"],
                                "member_code": e["member_code"], "element": e["element"],
                                "key_hash": hashlib.sha256(f"{v0.SALT}|{key}".encode()).hexdigest()[:20],
                                **{f"p_{m}": round(float(p[i]), 6) for m, p in p_new.items()}},
                               ensure_ascii=False) + "\n")  # fmt: skip
        for i, r in enumerate(worse_rows):
            f.write(json.dumps({"outcome": "worse", "area": area_of[r["bridge"]],
                                "bridge": r["bridge"], "span": r["span"],
                                "member_code": r["member_code"], "element": r["element"],
                                "damage_type": r["damage_type"], f"grade_{earlier}": r["grade"],
                                "key_hash": v0.key_hash(r),
                                **{f"p_{m}": round(float(p[i]), 6) for m, p in p_worse.items()}},
                               ensure_ascii=False) + "\n")  # fmt: skip
    manifest = {
        "registry": args.name, "earlier_year": earlier, "target_year": target,
        **({"fy2024_reports_open_at_fetch": sample.get("fy2024_reports_open")} if target == TARGET_V0
           else {"target_list_open_at_fetch": sample.get("target_list_open"),
                 "target_list_check": list_checks if v1 else None}),
        "sample_run_at": sample.get("run_at"),
        "areas": dict(Counter(area_of[f] for f in fids)),
        "forecasts": {"new_element": len(clean), "worse": len(worse_rows)},
        "xroad_elements": len(target_e), "kanto_training": {"elements": len(train_e),
                                                           "clean_elements_with_outcome": sum(e["y"] is not None for e in train_e),
                                                           "keys": len(train_k)},
        "with_climate": hits, "agreement": agreement(path, args.previous), "models": {"new_element": sorted(p_new), "worse": sorted(p_worse)},
        **({"national_training": national} if national else {}),
        **({"overlap_with": overlaps} if overlaps else {}),
        **({"kanto_reference": {"manifest": str(args.kanto_reference),
                                "sha256": v0.sha256(args.kanto_reference)}}
           if args.kanto_reference is not None else {}),
        "fetch_stopped": sample.get("stopped"),
        "listed": {str(y): len(set(fids) & listed(args.cache, y)) for y in args.report_listed},
        "versions": {"scikit_learn": sklearn.__version__,
                     "ml_uv_lock_sha256": v0.sha256(UV_LOCK) if UV_LOCK.is_file() else None},
        "sha256": {"registry": v0.sha256(path), "panel": v0.sha256(args.panel),
                   "no_damage": v0.sha256(args.no_damage),
                   "element_bridges": v0.sha256(args.element_bridges),
                   "module": v0.sha256(Path(__file__)), "registry_module": v0.sha256(Path(v0.__file__)),
                   "scoring_module": v0.sha256(Path(__file__).with_name("registry_score.py")),
                   "sample": v0.sha256(args.sample),
                   "climate_kanto": v0.sha256(args.climate_kanto),
                   "climate_zips": _folder_sha256(args.climate_cache, "*.zip"),
                   **({name: v0.sha256(path) for name, path in evidence.items()} if v1 else {})},
    }  # fmt: skip
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                            encoding="utf-8")  # fmt: skip
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    build = steps.add_parser(
        "build", help="forecast the sampled xROAD bridges and write the deposit"
    )
    build.add_argument("--cache", type=Path, required=True)
    build.add_argument("--sample", type=Path, required=True)
    build.add_argument("--list-checks", type=Path, default=None,
                       help="v1: the kept /list/ replies (default: list_checks/ beside --sample)")  # fmt: skip
    build.add_argument("--climate-cache", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--name", required=True,
                       help="the registry's name in the manifest (e.g. national forecast registry v1)")  # fmt: skip
    build.add_argument("--national-scored-sha256", default=None,
                       help="v1: refuse unless the scored registry has this sha256")  # fmt: skip
    build.add_argument("--kanto-reference", type=Path, default=None,
                       help="v1: a deposit's manifest whose Kanto inputs (panel, no-damage, "
                            "element bridges) must be the ones given")  # fmt: skip
    build.add_argument("--report-listed", type=int, nargs="*", default=[],
                       help="years whose cached lists are counted against the deposit's bridges "
                            "(v1: 2025, bridges inspected again and so likely missing in FY2026)")  # fmt: skip
    build.add_argument("--report-overlap", type=Path, nargs="*", default=[],
                       help="other cohorts' selections: the deposit reports its bridges in them")  # fmt: skip
    build.add_argument("--national-scored", type=Path, default=None,
                       help="v1: registry_score's rows file of the scored national registry; adds "
                            "models trained on it (*_national)")  # fmt: skip
    build.add_argument("--previous", type=Path, nargs="*", default=[],
                       help="earlier deposits' registry.jsonl.gz, to check their forecasts are kept")  # fmt: skip
    cv = steps.add_parser("cv", help="bridge-grouped cross-validation of new damage on Kanto")
    cv.add_argument("--out", type=Path, required=True, help="JSON file")
    cv.add_argument("--k", type=int, default=5)
    cv.add_argument("--n-boot", type=int, default=N_BOOT)
    cv.add_argument("--group-by", choices=["bridge", "office"], default="bridge")
    st = steps.add_parser("sites", help="fit only: site spread of new damage per element")
    st.add_argument("--out", type=Path, required=True, help="JSON file")
    st.add_argument("--k", type=int, default=5)
    st.add_argument("--n-boot", type=int, default=N_BOOT)
    cvn = steps.add_parser("cv-national",
                           help="exploration: national-trained against Kanto-trained forecasts, "
                                "bridge-grouped folds of the scored registry")  # fmt: skip
    cvn.add_argument("--cache", type=Path, required=True)
    cvn.add_argument("--scored", type=Path, required=True,
                     help="registry_score's rows file (names bridges; NAS only)")  # fmt: skip
    cvn.add_argument("--climate-cache", type=Path, required=True)
    cvn.add_argument("--out", type=Path, required=True, help="JSON file (names no bridge)")
    cvn.add_argument("--k", type=int, default=5)
    cvn.add_argument("--n-boot", type=int, default=N_BOOT)
    cvn.add_argument("--seed", type=int, default=0)
    desc = steps.add_parser("describe", help="how elements are recorded, Kanto and xROAD")
    desc.add_argument("--out", type=Path, required=True, help="JSON file")
    desc.add_argument("--cache", type=Path)
    desc.add_argument("--sample", type=Path)
    for sub in (build, cv, desc, st, cvn):
        sub.add_argument("--panel", type=Path, default=PANEL)
        sub.add_argument("--no-damage", type=Path, default=NO_DAMAGE)
        sub.add_argument("--element-bridges", type=Path, default=ELEMENT_BRIDGES)
    for sub in (build, cv, st):
        sub.add_argument("--climate-kanto", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=0)
    cvn.add_argument("--climate-kanto", type=Path, required=True)
    args = parser.parse_args(argv)
    steps_run = {"build": _build, "cv": _cv, "describe": _describe, "sites": _sites,
                 "cv-national": _cv_national}  # fmt: skip
    steps_run[args.step](args)


if __name__ == "__main__":
    main()
