"""S6: pairs in time order, the equalising transforms, and the clock's checks on two toy worlds."""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from cgm_ml.datasets.equalise import SIZE, degrade, equalise
from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.datasets.order_pairs import build, fold_of, image_path
from cgm_ml.eval.order import main, run

SALT = "test-salt"


# ------------------------------------------------------------------------------------ equalise
def _scene(size: tuple[int, int]) -> Image.Image:
    img = Image.new("RGB", size, (120, 110, 100))
    d = ImageDraw.Draw(img)
    w, h = size
    d.line([(w * 0.2, h * 0.3), (w * 0.8, h * 0.7)], fill=(30, 30, 30), width=max(1, w // 160))
    return img


def test_equalise_makes_resolutions_alike_and_degrade_blurs() -> None:
    big, small = equalise(_scene((1600, 1200))), equalise(_scene((1024, 768)))
    assert big.size == small.size == SIZE
    diff = np.abs(np.asarray(big, float) - np.asarray(small, float)).mean()
    assert diff < 6  # noqa: PLR2004 - the same scene from two cameras ends up alike
    assert equalise(_scene((900, 1200))).size == (SIZE[1], SIZE[0])  # portrait stays portrait

    def sharpness(img: Image.Image) -> float:
        a = np.asarray(img.convert("L"), float)
        return float(np.abs(np.diff(a, axis=1)).mean())

    assert sharpness(degrade(_scene((1600, 1200)))) < sharpness(big)


# --------------------------------------------------------------------------------- order pairs
def _cross(damage: str, unit: str, role: str, change: str, n_prev: int = 1) -> dict[str, Any]:
    return {"damage": damage, "bridge": f"b{unit}", "unit": unit, "role": role, "office": "01",
            "damage_type": "腐食", "member_class": "主桁", "change": change, "g0": "c",
            "g1": {"same": "c", "worse": "e", "better": "a"}[change],
            "progression": "repaired" if change == "better" else "no_change",
            "years_between_photos": 5.0,
            "previous": [{"image_hash": f"h{damage}{i}", "photo": "x", "shot": "20190601"}
                         for i in range(n_prev)],
            "current": [{"record_id": f"r{damage}", "photo": "y", "shot": "20240601"}]}  # fmt: skip


def _within(damage: str, unit: str, shots: list[str]) -> dict[str, Any]:
    return {"damage": damage, "bridge": f"b{unit}", "unit": unit, "role": "fit", "office": "01",
            "damage_type": "腐食", "member_class": "主桁", "degree": "c",
            "current": [{"record_id": f"w{damage}{i}", "photo": "z", "shot": s}
                        for i, s in enumerate(shots)]}  # fmt: skip


def _write_inputs(root: Path, cross: list[dict[str, Any]], within: list[dict[str, Any]]) -> None:
    write_jsonl_gz(root / "cross.jsonl.gz", cross)
    write_jsonl_gz(root / "within.jsonl.gz", within)
    photos = []
    for row in cross:
        photos += [{"id": f"prev:{p['image_hash']}", "images": [f"images/aa/{p['image_hash']}.jpg"]}
                   for p in row["previous"]]  # fmt: skip
    for row in cross + within:
        photos += [{"id": f"cur:{c['record_id']}",
                    "images": [f"../export/train/images/bb/{c['record_id']}.jpg"]}
                   for c in row["current"]]  # fmt: skip
    (root / "photos.jsonl").write_text("".join(json.dumps(p) + "\n" for p in photos), "utf-8")


def test_pairs_sets_weights_partners_and_paths(tmp_path: Path) -> None:
    units = [f"u{i}" for i in range(12)]
    cross = [_cross(f"d{i}", units[i % 12], "fit", "same", n_prev=2 if i == 0 else 1)
             for i in range(24)]  # fmt: skip
    within = [_within("w1", "u1", ["20240601", "20240601", "20240620"])]
    _write_inputs(tmp_path, cross, within)
    pairs, photos, counts = build(tmp_path, SALT, "miyabi")
    d0 = [p for p in pairs if p["set"] == "cross" and p["damage"] == "d0"]
    assert len(d0) == 2 and sum(p["weight"] for p in d0) == 1.0  # noqa: PLR2004
    assert sum(p["first"] for p in d0) == 1
    sets = {p["set"] for p in pairs}
    assert sets == {"cross", "diffday", "sameday", "mismatch"}
    for p in pairs:
        if p["set"] == "mismatch":
            assert p["partner_unit"] != p["unit"]
            assert fold_of(SALT, p["partner_unit"]) == p["fold"] == fold_of(SALT, p["unit"])
    diff = next(p for p in pairs if p["set"] == "diffday")
    assert (diff["earlier"], diff["later"], diff["days"]) == ("cur:ww10", "cur:ww12", 19)
    paths = {p["id"]: p["images"][0] for p in photos}
    assert paths["prev:hd00"] == "../pairs_previous/images/aa/hd00.jpg"
    assert paths["cur:rd0"] == "../train/images/bb/rd0.jpg"
    assert image_path("prev:x", "images/aa/x.jpg", "mac") == "../pairs/images/aa/x.jpg"
    assert counts["photos"] == len(photos)


# ------------------------------------------------------------------------------- the clock
def _world(tmp_path: Path, kind: str, seed: int = 0) -> tuple[list[dict[str, Any]], Path]:
    """Embeddings of toy photographs. ``deterioration``: a state axis grows with time and falls
    on repair, same camera. ``camera``: later photographs carry an era offset; nothing changes,
    and the degraded copies lose the offset."""
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    dim = 16
    state_axis, era_axis = np.eye(dim)[0], np.eye(dim)[1]
    cross = []
    for i in range(240):
        change = r.choices(["same", "worse", "better"], [0.7, 0.15, 0.15])[0]
        cross.append(_cross(f"d{i}", f"u{i % 40}", "fit", change))
    within = [_within(f"w{i}", f"u{i % 40}", ["20240601", "20240601", "20240625"])
              for i in range(80)]  # fmt: skip
    (tmp_path / "in").mkdir()
    _write_inputs(tmp_path / "in", cross, within)
    pairs, photos, _ = build(tmp_path / "in", SALT, "mac")
    base = {p["id"]: rng.normal(0, 1, dim) for p in photos}
    emb = {t: dict(base) for t in ("raw", "eq", "eqd")}
    for row in cross:
        prev, cur = (
            f"prev:{row['previous'][0]['image_hash']}",
            f"cur:{row['current'][0]['record_id']}",
        )
        if kind == "deterioration":
            step = {"same": 1.0, "worse": 3.0, "better": -3.0}[row["change"]]
            for t in emb:
                emb[t][cur] = emb[t][prev] + step * state_axis + rng.normal(0, 0.3, dim)
        else:
            for t in ("raw", "eq"):
                emb[t][cur] = emb[t][prev] + 2.0 * era_axis + rng.normal(0, 0.3, dim)
            emb["eqd"][cur] = emb["eq"][prev] + rng.normal(0, 0.3, dim)  # the era cue removed
    out = tmp_path / "emb"
    out.mkdir()
    ids = sorted(base)
    for t, table in emb.items():
        np.savez(out / f"{t}.npz", ids=np.array(ids), feats=np.array([table[i] for i in ids]))
    return pairs, out


def test_a_deterioration_clock_passes_and_a_camera_clock_fails(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    good_pairs, good_emb = _world(tmp_path / "a", "deterioration")
    bad_pairs, bad_emb = _world(tmp_path / "b", "camera")
    good = run(good_pairs, good_emb, transforms=("eq",), cs=(0.01,), n_boot=20)
    bad = run(bad_pairs, bad_emb, transforms=("eq",), cs=(0.01,), n_boot=20)
    g, b = good["variants"]["eq_C0.01"], bad["variants"]["eq_C0.01"]
    assert g["metrics"]["repairs"]["estimate"] > 0.9 and b["metrics"]["repairs"]["estimate"] < 0.7  # noqa: PLR2004
    assert g["metrics"]["order_same"]["estimate"] > 0.9  # noqa: PLR2004
    # a camera clock orders mismatched pairs nearly as well as matched ones
    assert b["metrics"]["era_share"]["estimate"] > g["metrics"]["era_share"]["estimate"] + 0.2  # noqa: PLR2004
    assert b["degrade_swap"]["later_degraded"] < b["degrade_swap"]["unchanged_accuracy"] - 0.2  # noqa: PLR2004
    assert g["gates"]["repairs"] and not b["gates"]["all"]


def test_cli_reads_fit_pairs_only(tmp_path: Path) -> None:
    pairs, emb = _world(tmp_path, "deterioration", seed=3)
    for p in pairs[::2]:
        p["role"] = "confirm"
    write_jsonl_gz(tmp_path / "pairs.jsonl.gz", pairs)
    out = tmp_path / "out"
    main(["--pairs", str(tmp_path / "pairs.jsonl.gz"), "--embeddings", str(emb), "--out", str(out),
          "--transforms", "eq", "--n-boot", "10"])  # fmt: skip
    report = json.loads((out / "order.json").read_text(encoding="utf-8"))
    assert report["roles"] == ["fit"]
    assert sum(report["counts"].values()) == sum(p["role"] == "fit" for p in pairs)
