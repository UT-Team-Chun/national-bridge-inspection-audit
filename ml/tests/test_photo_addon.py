"""S7's photo add-on: the earlier photograph beyond the record, on the same keys."""

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.photo_addon import main, photo_features


def _row(i: int, unit: int, event: int) -> dict[str, Any]:
    state = lambda g: {"grade": g, "factor_a": None, "factor_b": None, "measured": None,  # noqa: E731
                       "unit": None, "source": "row", "rows": 1}  # fmt: skip
    return {"damage": f"d{i}", "bridge": f"B{unit}", "unit": f"u{unit}", "role": "fit",
            "office": f"0{unit % 3}", "span": 1, "span_division": 0, "member_code": "Mg",
            "element": f"01{i % 20 + 1:02d}", "damage_code": "01", "damage_type": "腐食",
            "work_type": "S", "material": "S", "previous": state("c"),
            "current": state("d" if event else "c"), "key_coverage": 1.0, "years_between": 5.0,
            "bridge_age": 40, "salt_zone": None, "bridge_kind": None, "emergency_route": None}  # fmt: skip


def test_photo_features_and_an_add_on_where_the_photo_tells(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows, keys, ids, feats = [], [], [], []
    for i in range(2400):
        unit = i % 40
        latent = rng.normal()
        event = int(rng.random() < 1 / (1 + np.exp(-(-2.0 + 1.5 * latent))))
        rows.append(_row(i, unit, event))
        keys.append({"damage": f"d{i}", "previous": [{"id": f"prev:p{i}"}, {"id": "prev:none"}]})
        ids.append(f"prev:p{i}")
        v = rng.normal(0, 1, 32)
        v[0] = 3 * latent  # the photograph shows what the record does not (a leading direction)
        feats.append(v)
    panel = tmp_path / "elements.jsonl.gz"
    write_jsonl_gz(panel, rows)
    with gzip.open(tmp_path / "keys.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(k) + "\n" for k in keys)
    np.savez(tmp_path / "raw.npz", ids=np.array(ids), feats=np.array(feats, dtype=np.float16))
    photo = photo_features(tmp_path / "keys.jsonl.gz", tmp_path / "raw.npz")
    assert len(photo) == 2400 and photo["d0"].shape == (32,)  # noqa: PLR2004
    out = tmp_path / "out"
    main(["--panel", str(panel), "--keys", str(tmp_path / "keys.jsonl.gz"), "--embeddings",
          str(tmp_path / "raw.npz"), "--out", str(out), "--components", "4", "--n-boot", "20"])  # fmt: skip
    report = json.loads((out / "photo_addon_worse_k4.json").read_text(encoding="utf-8"))
    assert report["keys_with_photo"] == 2400  # noqa: PLR2004
    diff = report["differences"]["record_photo_minus_record"]["auroc"]
    assert diff["estimate"] > 0.1 and diff["low"] > 0  # noqa: PLR2004
