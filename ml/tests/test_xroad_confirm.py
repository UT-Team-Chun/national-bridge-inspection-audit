"""The confirmation cohort's pairs: the FY2025 window, the photographs the audit reads, the gate."""

from pathlib import Path

import pytest

from cgm_ml.datasets import xroad_confirm, xroad_pairs


def test_window_is_fy2025_only_while_building(monkeypatch: pytest.MonkeyPatch) -> None:
    national = xroad_pairs.WINDOW
    seen = []
    monkeypatch.setattr(
        xroad_pairs, "build", lambda *a: seen.append(xroad_pairs.WINDOW) or ([], [], {})
    )
    xroad_confirm.build([], {}, "s")
    assert seen == [xroad_confirm.WINDOW] and xroad_pairs.WINDOW == national


def test_only_the_audited_photographs_and_a_salted_within_sample() -> None:
    cross = [{"damage": "d", "current": [{"record_id": "c1"}, {"record_id": "c2"}],
              "previous": [{"image_hash": "p1"}, {"image_hash": "p2"}]}]  # fmt: skip
    within = [{"damage": f"w{i}", "damage_type": "腐食" if i % 4 else None,
               "current": [{"record_id": f"w{i}{k}"} for k in "abc"]}
              for i in range(xroad_confirm.WITHIN_SAMPLE + 2000)]  # fmt: skip
    kept = xroad_confirm.sample_within(within, "s")
    assert len(kept) == xroad_confirm.WITHIN_SAMPLE
    assert kept == xroad_confirm.sample_within(within, "s")
    assert all(w["damage_type"] for w in kept)  # the audit skips within damages without a type
    c, w = xroad_confirm.audited(cross, kept)
    assert c[0]["current"] == [{"record_id": "c1"}] and c[0]["previous"] == [{"image_hash": "p1"}]
    assert all(len(r["current"]) == 2 for r in w)


def test_gate_refuses_without_a_final_record(tmp_path: Path) -> None:
    salt = tmp_path / "SALT"
    salt.write_text("x")
    with pytest.raises(SystemExit, match="not final"):
        xroad_confirm.gate(salt, tmp_path / "final.json")
