"""The difference hash tells a resized copy from another photograph (synthetic images)."""

from pathlib import Path

import numpy as np
from PIL import Image

from cgm_ml.datasets.xroad_image_identity import SAME_BITS, dhash


def test_a_resized_recompressed_copy_is_the_same_and_another_photograph_is_not(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    scene = Image.fromarray((rng.random((60, 80, 3)) * 255).astype(np.uint8)).resize((1600, 1200))
    other = Image.fromarray((rng.random((60, 80, 3)) * 255).astype(np.uint8)).resize((1600, 1200))
    scene.save(tmp_path / "pdf.jpg", quality=60)
    scene.resize((1280, 960)).save(tmp_path / "db.jpg", quality=90)
    other.save(tmp_path / "other.jpg", quality=90)
    a, b, c = (dhash(tmp_path / n) for n in ("pdf.jpg", "db.jpg", "other.jpg"))
    assert int(np.sum(a != b)) <= SAME_BITS
    assert int(np.sum(a != c)) > SAME_BITS
