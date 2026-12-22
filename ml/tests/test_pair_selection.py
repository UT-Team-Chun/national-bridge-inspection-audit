from collections import Counter

from cgm_ml.eval.pair_selection import summarise


def test_summarise_shares() -> None:
    counts = Counter({
        ("R1", "corrosion", "worse", "b", True, True): 3,
        ("R1", "corrosion", "worse", "b", False, False): 1,
        ("R1", "corrosion", "same", "b", True, False): 1,
        ("R1", "corrosion", "same", "b", False, False): 4,
        ("R2", "cracking", "worse", "c", True, True): 2,
    })  # fmt: skip
    s = summarise(counts)
    worse = s["corrosion"]["R1|worse"]
    assert worse == {"damages": 4, "printed": 3, "paired": 3, "printed_share": 0.75, "paired_share": 0.75}
    same = s["corrosion"]["R1|same"]
    assert same["printed_share"] == 0.2
    assert same["paired"] == 0
    assert s["all"]["all|all"]["damages"] == 11
    assert s["cracking"]["R2|worse|by_previous_grade"]["c"]["printed"] == 2
