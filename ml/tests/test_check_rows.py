"""The reproduction check: same greedy labels, unparseable or missing answers count as different."""

import json

from cgm_ml.eval.check_rows import modal, share_same, share_same_modal


def _answer(degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": "腐食", "degree": degree,
                       "secondary": []}, ensure_ascii=False)  # fmt: skip


def test_share_same() -> None:
    ids = ["cur:a", "cur:b", "cur:c", "cur:d"]
    original = {"cur:a": _answer("c"), "cur:b": _answer("c"), "cur:c": _answer("d"), "cur:d": "x"}
    new = {"cur:a": _answer("c"), "cur:b": _answer("d"), "cur:c": "not json"}
    # a same; b different; c does not parse; d missing in the new job
    assert share_same(ids, original, new) == 0.25  # noqa: PLR2004


def test_modal_agreement_for_samples() -> None:
    assert modal([_answer("c"), _answer("d"), _answer("c"), "x"]) == ("腐食", "c")
    assert modal(["x", "y"]) is None
    original = {"cur:a": [_answer("c")] * 5 + [_answer("d")] * 3, "cur:b": [_answer("b")] * 8}
    new = {"cur:a": [_answer("c")] * 6 + [_answer("d")] * 2, "cur:b": [_answer("c")] * 8}
    assert share_same_modal(["cur:a", "cur:b"], original, new) == 0.5  # noqa: PLR2004
