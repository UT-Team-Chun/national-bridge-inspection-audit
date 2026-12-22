r"""Does each PDF photograph block hold the bureau database's photograph of the same number? (Kanto, 33 bridges)

``s_20261125_xroad_pairs_identity`` lists, for the damages paired from both the Kanto PDFs and our
bureau database, the first current and first previous photographs on both sides with the same number
(``data/xroad/recon/image_pairs.jsonl``). This compares each pair by a difference hash (64 bits of
the grey image at 9 x 8 pixels; resizing and recompression move it little, another photograph moves
it about half the bits) and counts how many pairs are within ``SAME_BITS`` bits. The database files are
the cached copies (at most 1,280 px) pushed to the NAS for this check. Counts only; no image is shown
or written. Writes ``data/xroad/recon/image_identity.json``.

Usage (onprem_k8s):
  render_jobs.py script --project ml --node gpu48_node --root national/repo --no-secret \
      -- -m cgm_ml.datasets.xroad_image_identity
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[4]
RECON = REPO_ROOT / "data/xroad/recon"
SAME_BITS = 10  # of 64


def dhash(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        grey = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=float)
    return (grey[:, 1:] > grey[:, :-1]).flatten()


def main() -> None:
    pairs = [json.loads(line) for line in (RECON / "image_pairs.jsonl").open(encoding="utf-8")]
    counts: Counter[str] = Counter()
    bits: dict[str, list[int]] = {}
    for p in pairs:
        group = f"{p['kind']} {p['role']}"
        pdf, db_img = REPO_ROOT / p["pdf"], REPO_ROOT / p["db"]
        if not pdf.is_file() or not db_img.is_file():
            counts[f"{group} file missing"] += 1
            continue
        d = int(np.sum(dhash(pdf) != dhash(db_img)))
        bits.setdefault(group, []).append(d)
        counts[f"{group} compared"] += 1
        counts[f"{group} same (<= {SAME_BITS} bits)"] += d <= SAME_BITS
    report = {
        "pairs": len(pairs), "counts": dict(sorted(counts.items())),
        "bits_quantiles": {g: {q: float(np.quantile(v, q / 100)) for q in (50, 90, 99)}
                           for g, v in sorted(bits.items())},
        "bits_histogram": {g: dict(sorted(Counter(min(b // 4 * 4, 32) for b in v).items()))
                           for g, v in sorted(bits.items())},
    }  # fmt: skip
    (RECON / "image_identity.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
