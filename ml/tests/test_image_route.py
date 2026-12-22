"""Both copies of a photograph, the PDF's and the bureau database's, read by the same rater (synthetic)."""

import json
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from cgm_ml.eval import image_route
from cgm_ml.eval.image_route import main


def _answer(degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": "腐食", "degree": degree,
                       "secondary": []}, ensure_ascii=False)  # fmt: skip


def _world(tmp_path: Path, n: int = 40) -> tuple[Path, Path, list[dict[str, Any]]]:
    photos, repo = tmp_path / "kanto", tmp_path / "repo"
    pairs = []
    for kind in ("current", "previous"):
        folder = photos / "export" / kind
        (folder / "images").mkdir(parents=True)
        rows = []
        for i in range(n):
            rid = f"{'cur' if kind == 'current' else 'prev'}:{i:04d}"
            Image.new("RGB", (64, 48), "gray").save(folder / "images" / f"{i}.jpg")
            rows.append(
                {
                    "id": rid,
                    "images": [f"images/{i}.jpg"],
                    "messages": [{"role": "user", "content": "x"}],
                }
            )
            db_img = repo / f"data/db/{kind}/{i}.jpg"
            db_img.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 48), "gray").save(db_img)
            pairs.append({"damage": f"d{i}", "change": "better" if i < 10 else "same", "damage_type": "腐食",
                          "unit": f"u{i % 8}", "role": "confirm" if i < 36 else "fit", "kind": kind,
                          "pdf": "unused", "db": f"data/db/{kind}/{i}.jpg", "pdf_id": rid,
                          "miyabi_id": f"{'cur' if kind == 'current' else 'prev'}:m{i}"})  # fmt: skip
        (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return photos, repo, pairs


def test_build_and_analyse(tmp_path: Path, monkeypatch: Any) -> None:
    photos, repo, pairs = _world(tmp_path)
    monkeypatch.setattr(image_route, "REPO", repo)
    (tmp_path / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    route = tmp_path / "route"
    main(
        [
            "build",
            "--pairs",
            str(tmp_path / "pairs.jsonl"),
            "--photos",
            str(photos),
            "--out",
            str(route),
        ]
    )
    rows = [json.loads(line) for line in (route / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 2 * 36  # two copies of each confirm photograph, current and previous
    assert (route / "shards/SHA256SUMS").is_file()
    # gpu48_node: repaired damages look milder now on both copies; Miyabi likewise
    for rater in ("e7", "e14"):
        for suffix, n in (("", 1), ("-n8", 8)):
            folder = route / "eval" / f"{rater}{suffix}"
            folder.mkdir(parents=True)
            lines = []
            for r in rows:
                i = int(r["id"].split(":")[-1])
                grade = "b" if (r["id"].startswith(("pdf|cur", "db|cur")) and i < 10) else "d"
                lines.append(json.dumps({"id": r["id"], "completions": [_answer(grade)] * n}))
            (folder / "outputs.jsonl").write_text("\n".join(lines) + "\n")
    root = tmp_path / "v1"
    (root / "eval").mkdir(parents=True)
    miyabi = [{"id": p["miyabi_id"], "completions": [_answer("b" if p["kind"] == "current" and int(p["damage"][1:]) < 10 else "d")]}
              for p in pairs]  # fmt: skip
    (root / "eval/greedy.jsonl").write_text("".join(json.dumps(m) + "\n" for m in miyabi))
    config = tmp_path / "audit.yaml"
    config.write_text(yaml.safe_dump({"root": "v1", "raters": {r: {"greedy": ["eval/greedy.jsonl"], "samples": []}
                                                               for r in ("E7", "E14")}}))  # fmt: skip
    out = tmp_path / "route.json"
    main(["analyse", "--pairs", str(tmp_path / "pairs.jsonl"), "--route", str(route),
          "--config", str(config), "--out", str(out), "--n-boot", "50"])  # fmt: skip
    report = json.loads(out.read_text())
    e7 = report["E7"]
    assert e7["photographs"] == 72  # noqa: PLR2004
    assert e7["same_greedy_label"] == 1.0
    assert e7["damages"] == 36  # noqa: PLR2004
    for route_name in ("pdf_gpu48", "db_gpu48", "db_miyabi"):
        assert e7[route_name]["repair_auroc"]["estimate"] == 1.0
