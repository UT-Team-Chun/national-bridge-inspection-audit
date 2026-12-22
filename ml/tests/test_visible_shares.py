"""Shares of recorded changes beyond the noise threshold (made-up visible changes)."""

import numpy as np
import pytest

from cgm_ml.eval.visible_shares import shares


def test_shares_split_each_change_at_the_threshold() -> None:
    kept, change, delta = [], [], []
    for u in range(10):
        for d, c in (
            (0.6, "worse"),
            (0.1, "worse"),
            (0.0, "same"),
            (-0.6, "better"),
            (0.7, "same"),
        ):
            kept.append({"unit": f"u{u}", "area": "四国", "damage_type": "腐食"})
            change.append(c)
            delta.append(d)
    out = shares(kept, np.array(change), np.array(delta), threshold=0.44, n_boot=50)
    o = out["overall"]
    assert o["worse"]["up"]["estimate"] == pytest.approx(0.5)
    assert o["worse"]["flat"]["estimate"] == pytest.approx(0.5)
    assert o["same"]["up"]["estimate"] == pytest.approx(0.5)  # one of the two same per unit is 0.7
    assert o["better"]["down"]["estimate"] == pytest.approx(1.0)
    assert out["by_region"] == {}  # fewer than 30 recorded worse in the region
