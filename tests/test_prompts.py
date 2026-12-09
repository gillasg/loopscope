import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopscope.prompts import (  # noqa: E402
    contains_match, donor_subset, exact_match, frames_subsample,
    load_prompts, normalize_answer, select_donor_indices,
    stratified_cal_test_split,
)

PROMPTS = os.path.join(os.path.dirname(__file__), "..", "prompts", "prompts.json")


def test_prompt_file_counts():
    ps = load_prompts(PROMPTS)
    assert len(ps) == 100
    assert [p["index"] for p in ps] == list(range(100))


def test_normalize_and_scoring():
    assert normalize_answer("  New-Delhi! ") == "new delhi"
    assert contains_match("The answer is 42.", "42")
    assert contains_match("New Delhi is the capital", "New Delhi")
    # token-boundary, not substring: 142 must not match 42, yen-not "ye"
    assert not contains_match("142", "42")
    assert exact_match("Paris", " paris ")
    assert not exact_match("Paris France", "Paris")


def test_splits_and_subsets():
    ps = load_prompts(PROMPTS)
    cal, test = stratified_cal_test_split(ps)
    assert len(cal) == 60 and len(test) == 40
    assert sorted(cal + test) == list(range(100))
    donors = select_donor_indices(ps, donor_subset(ps))
    assert len(donors) == 32
    for r, d in donors.items():
        assert ps[r]["category"] == ps[d]["category"]
        assert normalize_answer(ps[r]["expected"]) != normalize_answer(ps[d]["expected"])
    frames = frames_subsample(ps)
    assert len(frames) == 24


def test_donor_subset_size():
    ps = load_prompts(PROMPTS)
    assert len(donor_subset(ps)) == 32
