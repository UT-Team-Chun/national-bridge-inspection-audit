import json
from pathlib import Path

import pytest

from cgm_ml.eval.answers_record import main


def _tree(tmp_path: Path) -> Path:
    config = tmp_path / "ml/configs/c.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        'root: ../../photos\nraters:\n  E7:\n    greedy: ["eval/a/outputs.jsonl"]\n'
        '    samples: ["eval/a-n8/outputs.jsonl"]\n  E14:\n    greedy: ["eval/b/outputs.jsonl"]\n',
        encoding="utf-8",
    )
    photos = tmp_path / "photos"
    for rel in ("eval/a/outputs.jsonl", "eval/a-n8/outputs.jsonl", "eval/b/outputs.jsonl",
                "pairs/cross.jsonl.gz", "pairs/within.jsonl.gz", "blocks.jsonl.gz"):  # fmt: skip
        (photos / rel).parent.mkdir(parents=True, exist_ok=True)
        (photos / rel).write_text(rel, encoding="utf-8")
    return config


def test_record_holds_every_answer_file_the_pairs_and_the_blocks(tmp_path: Path) -> None:
    config = _tree(tmp_path)
    out = tmp_path / "answers_sha256.json"
    main(["--config", str(config), "--out", str(out)])
    record = json.loads(out.read_text(encoding="utf-8"))
    assert set(record) == {"eval/a/outputs.jsonl", "eval/a-n8/outputs.jsonl",
                           "eval/b/outputs.jsonl", "pairs/cross.jsonl.gz",
                           "pairs/within.jsonl.gz", "blocks.jsonl.gz"}  # fmt: skip
    with pytest.raises(SystemExit, match="written once"):
        main(["--config", str(config), "--out", str(out)])


def test_record_refuses_a_missing_or_empty_file(tmp_path: Path) -> None:
    config = _tree(tmp_path)
    (tmp_path / "photos/eval/b/outputs.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="eval/b/outputs.jsonl"):
        main(["--config", str(config), "--out", str(tmp_path / "r.json")])
    assert not (tmp_path / "r.json").exists()
