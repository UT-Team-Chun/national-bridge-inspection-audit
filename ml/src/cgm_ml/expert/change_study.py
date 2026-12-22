r"""The expert check of visible change (plan P1, S1, section 4 of its pre-registration): build.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.expert.change_study \\
        --sample ../docs/research/measurements/p1_audit/half_b_n8/expert_sample_E7.json \\
        --rater-config configs/audit.yaml \\
        --audit-json ../docs/research/measurements/p1_audit/half_b_n8/audit.json \\
        --chubu-sample ../docs/research/measurements/chubu/audit/expert_sample_E7.json \\
        --raters R1 R2 R3 R4 --out-dir ../data/derived/inspection_vlm/v1/expert/change_study

Items: the audit's two-phase sample (damages of half B drawn per cell of recorded change x visible
change) and, as controls, damages photographed twice at one inspection with one recorded grade
(the same state), about ``CONTROL_SHARE`` of the items, drawn from half B in salted order. Each item
goes to ``RATERS_PER_ITEM`` raters (balanced, salted), its two photographs in an order drawn per item
(salted), so that no rater learns which is the earlier from a fixed side. Writes
``workbooks/<rater>_<nn>.xlsx`` (``cgm_ml.expert.change_workbook``, ``PER_FILE`` rows each),
``key.jsonl`` (item -> damage, kind, cell, which photograph is the previous one) and
``manifest.json`` (counts, seed, the inputs' sha256).

Checks on the raters (added 2026-11-30, before any workbook was made; change log of the
pre-registration), described only and never part of the estimates: each file holds
``ATTENTION_PER_FILE`` attention rows (one of the rater's cross items' current photograph shown on
both sides: Q1 同程度 and Q4 同じ場所 are expected), and each rater's last file repeats
``REPEAT_SHARE`` of their cross items with the photographs swapped (test-retest). Rows within a
file are in salted order. The workbooks show MLIT photographs and the
key unblinds them: both stay under data/derived (gitignored) and go out only through the lab's
Drive, once the raters are confirmed to be within the data agreement.

Added 2026-12-07 (before any workbook was made; change log of the pre-registration, items (1)-(4)):

- **The Chubu stratum** (item (3)): ``--draw-chubu OUT`` draws it once, from
  ``chubu_v1/pairs_main`` (never ``chubu_v1/pairs``: ``refuse_unfiltered_chubu``), every unit (the
  Chubu audit read them all): the 9 cells of recorded change x E7's visible change beyond Chubu's
  noise floor (the threshold of Chubu's ``audit.json``, 0.444), ``CHUBU_PER_CELL`` damages per cell
  in the order of ``salted_digest(salt, "expert-sample", damage)`` with the Chubu dataset's salt
  (``cgm_ml.eval.audit.expert_sample``), and ``CHUBU_CONTROLS`` controls from pairs_main's
  same-inspection pairs in salted order. The file (cell sizes, the damages drawn with their visible
  change, the controls) is committed with its sha256 before any workbook is made; ``--chubu-sample``
  then mixes these items into the same workbooks, with the same blinding (order, grades, control,
  and which bureau: item ids and the shown context do not tell), checks and raters per item.
- **The key** records per item its ``cohort`` (``kanto`` or ``chubu``), ``stratum`` and the stratum's
  population ``stratum_size`` (N_h; None for a control), ``damage_type``, ``recorded_grades``
  (previous and current; a control's two photographs share one grade), ``cluster`` (the site unit,
  for the stratified cluster bootstrap) and, with ``--rater-config`` (the audit's rater, E7), each
  photograph's ``visible_severity``, the types its answers name (``rater_answers``) and the
  continuous visible change ``delta_v`` (current minus previous: the value the cells were cut on;
  with ``--audit-json`` every sampled damage's cell is checked against it).
- **Q6 and Q7** (item (4)) are asked on the rows whose shown type is 腐食 or 防食機能の劣化.

Added 2026-12-08 (before any workbook was made; same change log): with ``--rater-config`` and the
noise floor (``--audit-json``, or the Chubu draw's threshold), every cross item also records
``stratum_type_size``, N_{h,t}: the first phase's damages of its cell and its damage type, counted
by ``expert_sample`` itself on each type's pairs (the same cells, the same pairs without a readable
answer left out). The types' counts of a cell must add up to the sample's N_h. The analysis weights
the per-type estimates N_{h,t} / m_{h,t} with them.
"""

import argparse
import datetime
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from alg.core.inspection_record.schema import Setting, parse_completion
from alg.core.inspection_record.splits import salted_digest, salted_fraction
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.datasets.inspection_pairs import CONFIRM, previous_image, read_jsonl_gz
from cgm_ml.eval.audit import Rater, expert_sample, first_current, first_previous, half, load_rater
from cgm_ml.eval.audit_strata import refuse_unfiltered_chubu
from cgm_ml.expert.change_workbook import BOUNDARY_TYPES, ChangeItem, build_change_workbook

CONTROL_SHARE = 0.10
RATERS_PER_ITEM = 2
PER_FILE = 45
ATTENTION_PER_FILE = 2  # the same photograph twice: Q1 同程度 and Q4 同じ場所 expected
REPEAT_SHARE = 0.05  # of a rater's cross items, shown again in their last file, sides swapped
TITLE = "同じ損傷を 2 回撮った写真の見比べ（橋梁定期点検）"
KANTO, CHUBU = "kanto", "chubu"
COHORTS = (KANTO, CHUBU)
CHUBU_PER_CELL = 10  # damages per cell of the Chubu stratum (every damage of a smaller cell)
CHUBU_CONTROLS = 10  # same-inspection controls added to the Chubu stratum
CHUBU_THRESHOLD = 4 / 9  # E7's noise floor in Chubu's audit (audit.json: 0.444); a cross-check
DEFAULT_RATER = "E7"
UNPARSED = "unparsed"
REPO = Path(__file__).resolve().parents[4]
CONFIGS = Path(__file__).resolve().parents[3] / "configs"


def _finite(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def answer_types(rater: Rater, photo_id: str) -> dict[str, int]:
    """How many of the rater's answers on a photograph (greedy and samples) name each damage type
    (``損傷なし`` for no damage or grade a, ``unparsed`` for an answer that does not parse)."""
    answers = [rater.greedy[photo_id]] if photo_id in rater.greedy else []
    answers += rater.samples.get(photo_id, [])
    counts: Counter[str] = Counter()
    for text in answers:
        out = parse_completion(text, Setting.PM, strict=False).output
        if out is None:
            counts[UNPARSED] += 1
        elif out.damage_type == NO_DAMAGE or out.degree == "a":
            counts[NO_DAMAGE] += 1
        else:
            counts[out.damage_type] += 1
    return dict(sorted(counts.items()))


def rater_fields(
    rater: Rater | None, damage_type: str, photos: Mapping[str, str]
) -> dict[str, Any]:
    """The audit rater's reading of an item's photographs (side -> photo id): the visible severity
    of the recorded damage, the types its answers name and, for a cross item, the visible change
    (current minus previous; None when either side has no readable answer)."""
    if rater is None:
        return {}
    severity = {s: _finite(rater.severity(p, damage_type)) for s, p in photos.items()}
    out: dict[str, Any] = {"visible_severity": severity,
                           "rater_answers": {s: answer_types(rater, p) for s, p in photos.items()}}  # fmt: skip
    if "previous" in severity:
        p, c = severity["previous"], severity["current"]
        out["delta_v"] = None if p is None or c is None else c - p
    return out


def visible_cell(delta: float, threshold: float) -> str:
    """The audit's visible change: up, flat or down beyond the noise floor."""
    return "up" if delta > threshold else ("down" if delta < -threshold else "flat")


def stratum_type_sizes(
    cross: Sequence[Mapping[str, Any]], rater: Rater, threshold: float
) -> dict[str, dict[str, int]]:
    """N_{h,t}: cell -> damage type -> the first phase's damages, each type's pairs put through
    ``expert_sample`` (its cells and its handling of pairs without a readable answer; nothing is
    drawn)."""
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in cross:
        by_type[r["damage_type"]].append(r)
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for damage_type, rows in sorted(by_type.items()):
        for cell, v in expert_sample(rows, rater, threshold, 0, "")["cells"].items():
            out[cell][damage_type] = int(v["size"])
    return dict(out)


def pick_controls(
    within: Sequence[Mapping[str, Any]], salt: str, n: int
) -> list[Mapping[str, Any]]:
    """``n`` damages photographed twice at one inspection with one grade, in salted order."""
    return sorted((w for w in within if len(w["current"]) >= 2),
                  key=lambda w: salted_digest(salt, "change-control", w["damage"]))[:n]  # fmt: skip


def cohort_items(  # noqa: PLR0913 - the cohort's inputs and its own options
    sample: Mapping[str, Any],
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    salt: str,
    *,
    cohort: str = KANTO,
    n_controls: int | None = None,
    rater: Rater | None = None,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """One cohort's items, not yet numbered (``number_items``): the sampled cross damages and the
    controls, each with its photograph order (``first_is_previous`` for cross items; controls show
    the two current photographs) and the 2026-12-07 fields (module docstring). ``n_controls``
    defaults to ``CONTROL_SHARE`` of the items; a sample that lists its ``controls`` (the Chubu draw)
    must match the salted draw. With ``rater`` and ``threshold`` every cross item's cell is checked
    against its visible change, and every cross item records ``stratum_type_size`` (N_{h,t},
    ``stratum_type_sizes``), whose types must add up to the sample's N_h."""
    by_damage = {r["damage"]: r for r in cross}
    sizes = {cell: v.get("size") for cell, v in sample.get("cells", {}).items()}
    items: list[dict[str, Any]] = []
    mismatched: list[str] = []
    by_type = (
        stratum_type_sizes(cross, rater, threshold)
        if rater is not None and threshold is not None
        else None
    )
    if by_type is not None:
        for cell, size in sorted(sizes.items()):
            counted = sum(by_type.get(cell, {}).values())
            if size is not None and counted != int(size):
                mismatched.append(f"cell {cell}: {size} damages in the sample, {counted} counted")
    for entry in sample["damages"]:
        r = by_damage[entry["damage"]]
        cell = entry["cell"]
        flip = salted_fraction(salt, "change-order", r["damage"]) < 0.5
        item = {"kind": "cross", "damage": r["damage"], "cell": cell,
                "damage_type": r["damage_type"], "member_class": r["member_class"],
                "material": r["material"], "previous": r["previous"][0]["image_hash"],
                "current": r["current"][0]["record_id"], "first_is_previous": flip,
                "cohort": cohort, "stratum": cell, "stratum_size": sizes.get(cell),
                "cluster": r.get("unit"),
                "recorded_grades": {"previous": r.get("g0"), "current": r.get("g1")}}  # fmt: skip
        for k in ("delta_v", "visible_severity"):
            if entry.get(k) is not None:
                item[k] = entry[k]
        drawn = item.get("delta_v")
        item.update(rater_fields(rater, r["damage_type"],
                                 {"previous": first_previous(r), "current": first_current(r)}))  # fmt: skip
        if (
            drawn is not None
            and item.get("delta_v") is not None
            and not math.isclose(drawn, item["delta_v"], abs_tol=1e-9)
        ):
            mismatched.append(f"{r['damage']}: delta_v {drawn} drawn, {item['delta_v']} now")
        if threshold is not None and item.get("delta_v") is not None:
            seen = visible_cell(item["delta_v"], threshold)
            if seen != cell.split("|", 1)[1]:
                mismatched.append(f"{r['damage']}: cell {cell}, visible change {seen}")
        elif threshold is not None:
            mismatched.append(f"{r['damage']}: no visible change to check the cell {cell}")
        if by_type is not None:
            item["stratum_type_size"] = by_type.get(cell, {}).get(r["damage_type"], 0)
        items.append(item)
    if mismatched:
        msg = f"{cohort}: the sample does not match the rater: {mismatched[:5]}"
        raise ValueError(msg)
    if n_controls is None:
        n_controls = round(len(items) * CONTROL_SHARE / (1 - CONTROL_SHARE))
    controls = pick_controls(within, salt, n_controls)
    listed = sample.get("controls")
    if listed is not None and list(listed) != [w["damage"] for w in controls]:
        msg = f"{cohort}: the sample's controls are not the salted draw from these pairs"
        raise ValueError(msg)
    for w in controls:
        photos = {"first": f"cur:{w['current'][0]['record_id']}",
                  "second": f"cur:{w['current'][1]['record_id']}"}  # fmt: skip
        items.append({"kind": "control", "damage": w["damage"], "cell": "control",
                      "damage_type": w["damage_type"], "member_class": w["member_class"],
                      "material": w["material"], "first": w["current"][0]["record_id"],
                      "second": w["current"][1]["record_id"], "cohort": cohort,
                      "stratum": "control", "stratum_size": None, "cluster": w.get("unit"),
                      "recorded_grades": {"first": w.get("degree"), "second": w.get("degree")},
                      **rater_fields(rater, w["damage_type"], photos)})  # fmt: skip
    for it in items:
        it["_order"] = salted_digest(salt, "change-item", it["damage"])
    return items


def number_items(*cohorts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The cohorts' items in one salted order (each cohort's own salt), numbered C0001...: the id
    does not tell the cohort."""
    pooled = sorted((it for group in cohorts for it in group),
                    key=lambda it: (it["_order"], it["cohort"], it["damage"]))  # fmt: skip
    return [{**{k: v for k, v in it.items() if k != "_order"}, "item_id": f"C{i:04d}"}
            for i, it in enumerate(pooled, start=1)]  # fmt: skip


def plan_items(  # noqa: PLR0913 - the cohort's inputs and its own options
    sample: Mapping[str, Any],
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    salt: str,
    *,
    cohort: str = KANTO,
    n_controls: int | None = None,
    rater: Rater | None = None,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """The study's items of one cohort, numbered (``cohort_items``)."""
    return number_items(cohort_items(sample, cross, within, salt, cohort=cohort,
                                     n_controls=n_controls, rater=rater, threshold=threshold))  # fmt: skip


def draw_chubu_sample(  # noqa: PLR0913 - the draw's inputs, as registered
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    rater: Rater,
    threshold: float,
    salt: str,
    *,
    per_cell: int = CHUBU_PER_CELL,
    n_controls: int = CHUBU_CONTROLS,
) -> dict[str, Any]:
    """The Chubu stratum (2026-12-07, item (3)): the audit's two-phase draw (``expert_sample``) on
    Chubu's pairs with its salt and noise floor, each damage with its visible change, and the
    controls in salted order."""
    sample = expert_sample(cross, rater, threshold, per_cell, salt)
    by_damage = {r["damage"]: r for r in cross}
    damages = []
    for entry in sample["damages"]:
        r = by_damage[entry["damage"]]
        fields = rater_fields(rater, r["damage_type"],
                              {"previous": first_previous(r), "current": first_current(r)})  # fmt: skip
        damages.append({**entry, "delta_v": fields["delta_v"],
                        "visible_severity": fields["visible_severity"]})  # fmt: skip
    return {"cohort": CHUBU, "threshold": threshold, "per_cell": per_cell,
            "cross": len(cross), "cells": sample["cells"], "damages": damages,
            "controls": [w["damage"] for w in pick_controls(within, salt, n_controls)]}  # fmt: skip


def assign(
    items: Sequence[Mapping[str, Any]], raters: Sequence[str], salt: str
) -> dict[str, list[str]]:
    """``RATERS_PER_ITEM`` raters per item, balanced: each item goes to the raters with the fewest
    items so far (ties in salted order)."""
    load: Counter[str] = Counter({r: 0 for r in raters})
    out: dict[str, list[str]] = defaultdict(list)
    for it in items:
        ranked = sorted(
            raters, key=lambda r: (load[r], salted_digest(salt, "change-rater", it["item_id"], r))
        )
        for rater in ranked[: min(RATERS_PER_ITEM, len(raters))]:
            out[rater].append(it["item_id"])
            load[rater] += 1
    return dict(out)


def lay_out(
    items: Sequence[Mapping[str, Any]], plan: Mapping[str, Sequence[str]], salt: str
) -> tuple[list[dict[str, Any]], dict[str, list[list[str]]]]:
    """Each rater's files (``PER_FILE`` assigned items each) with the checks added: the attention
    rows of every file and the repeats in the last file. Returns the check items (each naming its
    rater and the item it comes from) and rater -> files of item ids, rows in salted order."""
    by_id = {it["item_id"]: it for it in items}
    checks: list[dict[str, Any]] = []
    files: dict[str, list[list[str]]] = {}
    for rater, ids in sorted(plan.items()):
        chunks = [list(ids[s : s + PER_FILE]) for s in range(0, len(ids), PER_FILE)]
        cross = [i for i in ids if by_id[i]["kind"] == "cross"]
        n_repeat = max(1, round(len(cross) * REPEAT_SHARE)) if cross else 0
        for source in sorted(cross, key=lambda i: salted_digest(salt, "change-repeat", rater, i))[
            :n_repeat
        ]:
            it = by_id[source]
            repeat = {**it, "kind": "repeat", "of": source, "raters": [rater],
                      "item_id": f"R{sum(c['kind'] == 'repeat' for c in checks) + 1:04d}",
                      "first_is_previous": not it["first_is_previous"]}  # fmt: skip
            checks.append(repeat)
            chunks[-1].append(repeat["item_id"])
        for chunk in chunks:
            sources = sorted(
                (i for i in chunk if i in by_id and by_id[i]["kind"] == "cross"),
                key=lambda i: salted_digest(salt, "change-attention", rater, i),
            )[:ATTENTION_PER_FILE]
            for source in sources:
                it = by_id[source]
                check = {"kind": "attention", "of": source, "raters": [rater],
                         "item_id": f"A{sum(c['kind'] == 'attention' for c in checks) + 1:04d}",
                         "damage": it["damage"], "cell": "attention",
                         "damage_type": it["damage_type"], "member_class": it["member_class"],
                         "material": it["material"], "photo": it["current"],
                         "cohort": it.get("cohort", KANTO)}  # fmt: skip
                checks.append(check)
                chunk.append(check["item_id"])
            chunk.sort(key=lambda i: salted_digest(salt, "change-row", rater, i))
        files[rater] = chunks
    return checks, files


def context(it: Mapping[str, Any]) -> str:
    material = f"（{it['material']}）" if it.get("material") else ""
    return f"{it['damage_type']}\n{it['member_class']}{material}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Source:
    """Where one cohort's photographs are: the dataset root with its golds and splits."""

    root: Path
    golds: Mapping[str, Mapping[str, Any]]
    assignment: Mapping[str, Mapping[str, Any]]

    @classmethod
    def read(cls, root: Path) -> "Source":
        return cls(root, {g["record_id"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")},
                   {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")})  # fmt: skip

    def current(self, record_id: str) -> Path:
        h = self.golds[record_id]["image_hash"]
        split = self.assignment[record_id]["split"]
        return self.root / "export" / split / "images" / h[:2] / f"{h}.jpg"

    def previous(self, image_hash: str) -> Path:
        return previous_image(self.root, image_hash)


@dataclass(frozen=True)
class ChubuInputs:
    """The Chubu stratum's inputs: the dataset root (SALT, golds, splits, images), the pairs the
    audit read (``chubu_v1/pairs_main``), the committed draw and, optionally, the rater's config."""

    root: Path
    pairs: Path
    sample: Path
    rater_config: Path | None = None
    allow_unfiltered: bool = False


def read_chubu_pairs(
    pairs: Path, *, allow_unfiltered: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Chubu's (cross, within) from the audit's pairs: ``chubu_v1/pairs`` is refused
    (``refuse_unfiltered_chubu``), and every pair must be a confirm unit's (as the audit's
    ``--all-units`` requires)."""
    refuse_unfiltered_chubu(pairs, allow_unfiltered)
    cross = read_jsonl_gz(pairs / "cross.jsonl.gz")
    within = read_jsonl_gz(pairs / "within.jsonl.gz")
    if any(r["role"] != CONFIRM for r in [*cross, *within]):
        msg = f"{pairs}: some pairs are not confirm (fit): refused"
        raise ValueError(msg)
    return cross, within


def read_rater(config_path: Path, name: str) -> Rater:
    """The audit's rater ``name`` from an audit config (``configs/audit*.yaml``)."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return load_rater(config["raters"][name], (config_path.parent / config["root"]).resolve())


def audit_threshold(audit_json: Path, name: str, *, pairs_folder: str | None = None) -> float:
    """The noise floor the audit cut the cells on (``raters[name].threshold``); with
    ``pairs_folder``, the audit must have read a folder of that name."""
    audit = json.loads(audit_json.read_text(encoding="utf-8"))
    if pairs_folder is not None and Path(str(audit.get("pairs", ""))).name != pairs_folder:
        msg = f"{audit_json} read {audit.get('pairs')}, not {pairs_folder}"
        raise ValueError(msg)
    return float(audit["raters"][name]["threshold"])


def build(  # noqa: PLR0913 - every option of the command line
    root: Path,
    sample_path: Path,
    raters: Sequence[str],
    out_dir: Path,
    *,
    force: bool = False,
    rater_config: Path | None = None,
    rater_name: str = DEFAULT_RATER,
    audit_json: Path | None = None,
    chubu: ChubuInputs | None = None,
) -> dict[str, Any]:
    if (out_dir / "key.jsonl").exists() and not force:
        msg = f"{out_dir / 'key.jsonl'} exists (use --force to rebuild)"
        raise SystemExit(msg)
    salt = (root / "SALT").read_text(encoding="utf-8").strip()
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    cross = [r for r in read_jsonl_gz(root / "pairs/cross.jsonl.gz")
             if r["role"] == CONFIRM and half(r["unit"], salt) == "B"]  # fmt: skip
    within = [r for r in read_jsonl_gz(root / "pairs/within.jsonl.gz")
              if r["role"] == CONFIRM and half(r["unit"], salt) == "B"]  # fmt: skip
    rater = read_rater(rater_config, rater_name) if rater_config else None
    threshold = audit_threshold(audit_json, rater_name) if audit_json and rater else None
    groups = [cohort_items(sample, cross, within, salt, cohort=KANTO, rater=rater,
                           threshold=threshold)]  # fmt: skip
    sources = {KANTO: Source.read(root)}
    if chubu is not None:
        c_salt = (chubu.root / "SALT").read_text(encoding="utf-8").strip()
        c_sample = json.loads(chubu.sample.read_text(encoding="utf-8"))
        if c_sample.get("cohort", CHUBU) != CHUBU:
            msg = f"{chubu.sample} is not a Chubu draw"
            raise SystemExit(msg)
        c_cross, c_within = read_chubu_pairs(chubu.pairs, allow_unfiltered=chubu.allow_unfiltered)
        c_rater = (
            read_rater(chubu.rater_config, rater_name) if rater and chubu.rater_config else None
        )
        groups.append(cohort_items(c_sample, c_cross, c_within, c_salt, cohort=CHUBU,
                                   n_controls=len(c_sample.get("controls", [])) or CHUBU_CONTROLS,
                                   rater=c_rater,
                                   threshold=c_sample.get("threshold") if c_rater else None))  # fmt: skip
        sources[CHUBU] = Source.read(chubu.root)
    items = number_items(*groups)
    plan = assign(items, raters, salt)
    checks, layout = lay_out(items, plan, salt)
    by_id = {it["item_id"]: it for it in (*items, *checks)}
    files = []
    for rater_id, chunks in sorted(layout.items()):
        for n, chunk in enumerate(chunks, start=1):
            rows = []
            for item_id in chunk:
                it = by_id[item_id]
                source = sources[it.get("cohort", KANTO)]
                if it["kind"] in ("cross", "repeat"):
                    prev = source.previous(it["previous"])
                    cur = source.current(it["current"])
                    first, second = (prev, cur) if it["first_is_previous"] else (cur, prev)
                elif it["kind"] == "attention":
                    first = second = source.current(it["photo"])
                else:
                    first = source.current(it["first"])
                    second = source.current(it["second"])
                rows.append(ChangeItem(item_id, first, second, context(it),
                                       boundary=it["damage_type"] in BOUNDARY_TYPES))  # fmt: skip
            path = build_change_workbook(rows, out_dir / "workbooks" / f"{rater_id}_{n:02d}.xlsx",
                                         title=TITLE)  # fmt: skip
            files.append(path.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "key.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            raters_of = [r for r, ids in plan.items() if it["item_id"] in ids]
            f.write(json.dumps({**it, "raters": raters_of}, ensure_ascii=False) + "\n")
        for it in checks:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    kanto = [it for it in items if it["cohort"] == KANTO]
    manifest: dict[str, Any] = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample": {"path": str(sample_path), "sha256": _sha256(sample_path)},
        "items": dict(Counter(it["kind"] for it in (*items, *checks))),
        "cells": dict(Counter(it["cell"] for it in kanto)),
        "cohorts": {c: {"items": dict(Counter(it["kind"] for it in items if it["cohort"] == c)),
                        "cells": dict(Counter(it["cell"] for it in items if it["cohort"] == c))}
                    for c in COHORTS if any(it["cohort"] == c for it in items)},
        "boundary_items": sum(it["damage_type"] in BOUNDARY_TYPES for it in items),
        "raters": {r: sum(map(len, chunks)) for r, chunks in sorted(layout.items())},
        "files": files,
        "raters_per_item": RATERS_PER_ITEM,
        "per_file": PER_FILE,
    }  # fmt: skip
    if rater is not None:
        manifest["rater"] = {"name": rater_name, "config": str(rater_config),
                             "audit": str(audit_json) if audit_json else None,
                             "threshold": threshold}  # fmt: skip
    if chubu is not None:
        manifest["chubu"] = {"sample": {"path": str(chubu.sample), "sha256": _sha256(chubu.sample)},
                             "pairs": str(chubu.pairs),
                             "rater_config": str(chubu.rater_config) if chubu.rater_config else None}  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")  # fmt: skip
    return manifest


def draw_chubu(  # noqa: PLR0913 - every option of the command line
    out: Path,
    root: Path,
    pairs: Path,
    rater_config: Path,
    audit_json: Path,
    *,
    rater_name: str = DEFAULT_RATER,
    allow_unfiltered: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Draw the Chubu stratum once and write it (to be committed with its sha256 before any
    workbook is made)."""
    if out.exists() and not force:
        msg = f"{out} exists: the Chubu draw is made once (use --force to redraw)"
        raise SystemExit(msg)
    cross, within = read_chubu_pairs(pairs, allow_unfiltered=allow_unfiltered)
    threshold = audit_threshold(audit_json, rater_name, pairs_folder=Path(pairs).name)
    if not math.isclose(threshold, CHUBU_THRESHOLD, abs_tol=1e-3):
        msg = f"{audit_json}: threshold {threshold}, registered {CHUBU_THRESHOLD:.3f}"
        raise SystemExit(msg)
    salt = (root / "SALT").read_text(encoding="utf-8").strip()
    sample = draw_chubu_sample(
        cross, within, read_rater(rater_config, rater_name), threshold, salt
    )
    sample = {"rater": rater_name, "pairs": str(pairs), "audit": str(audit_json),
              "audit_sha256": _sha256(audit_json), **sample}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sample, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return sample


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=REPO / "data/derived/inspection_vlm/v1")
    parser.add_argument("--sample", type=Path, help="Kanto's expert sample (the audit's draw)")
    parser.add_argument("--raters", nargs="+")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rater", default=DEFAULT_RATER, help="the audit rater (E7)")
    parser.add_argument("--rater-config", type=Path,
                        help="Kanto's audit config: record each item's visible change and answers")  # fmt: skip
    parser.add_argument("--audit-json", type=Path,
                        help="Kanto's audit.json: check every sampled cell against the rater")  # fmt: skip
    parser.add_argument("--chubu-sample", type=Path, help="the committed Chubu draw")
    parser.add_argument(
        "--chubu-root", type=Path, default=REPO / "data/derived/inspection_vlm/chubu_v1"
    )
    parser.add_argument("--chubu-pairs", type=Path, help="default: <chubu-root>/pairs_main")
    parser.add_argument("--chubu-config", type=Path, default=CONFIGS / "audit_chubu.yaml")
    parser.add_argument("--chubu-audit", type=Path,
                        default=REPO / "docs/research/measurements/chubu/audit/audit.json")  # fmt: skip
    parser.add_argument("--draw-chubu", type=Path, metavar="OUT",
                        help="draw the Chubu stratum into OUT and stop")  # fmt: skip
    parser.add_argument("--allow-unfiltered-chubu", action="store_true",
                        help="read chubu_v1/pairs although chubu_v1/pairs_main exists")  # fmt: skip
    args = parser.parse_args(argv)
    chubu_pairs = args.chubu_pairs or args.chubu_root / "pairs_main"
    if args.draw_chubu:
        sample = draw_chubu(args.draw_chubu, args.chubu_root, chubu_pairs, args.chubu_config,
                            args.chubu_audit, rater_name=args.rater,
                            allow_unfiltered=args.allow_unfiltered_chubu, force=args.force)  # fmt: skip
        print(json.dumps({k: v for k, v in sample.items() if k not in ("damages", "controls")},
                         ensure_ascii=False, indent=1))  # fmt: skip
        print(f"wrote {args.draw_chubu} (sha256 {_sha256(args.draw_chubu)})")
        return
    if not (args.sample and args.raters and args.out_dir):
        parser.error("--sample, --raters and --out-dir are required (or --draw-chubu)")
    chubu = (
        ChubuInputs(args.chubu_root, chubu_pairs, args.chubu_sample, args.chubu_config,
                    args.allow_unfiltered_chubu)
        if args.chubu_sample
        else None
    )  # fmt: skip
    manifest = build(args.root, args.sample, args.raters, args.out_dir, force=args.force,
                     rater_config=args.rater_config, rater_name=args.rater,
                     audit_json=args.audit_json, chubu=chubu)  # fmt: skip
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
