"""Prompt loading, answer normalization/scoring, subset selection."""
import json
import re

CATEGORIES = ("arithmetic", "logic", "factual")


def load_prompts(path):
    with open(path) as f:
        data = json.load(f)
    prompts = data["prompts"] if isinstance(data, dict) else data
    assert len(prompts) == 100, f"expected 100 prompts, got {len(prompts)}"
    counts = {c: sum(1 for p in prompts if p["category"] == c) for c in CATEGORIES}
    assert counts == {"arithmetic": 34, "logic": 33, "factual": 33}, counts
    ids = [p["id"] for p in prompts]
    assert len(set(ids)) == 100
    for p in prompts:
        assert p["prompt"] and p["expected"]
    return prompts


def normalize_answer(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text):
    return normalize_answer(text).split()


def contains_match(generated, expected):
    """Normalized token-boundary containment (not raw substring)."""
    g, e = _tokens(generated), _tokens(expected)
    if not e:
        return False
    return any(g[i:i + len(e)] == e for i in range(len(g) - len(e) + 1))


def exact_match(generated, expected):
    return normalize_answer(generated) == normalize_answer(expected)


def score_generation(generated, expected):
    return {
        "exact": exact_match(generated, expected),
        "contains": contains_match(generated, expected),
    }


def stratified_cal_test_split(prompts, n_cal_per_category=20):
    """Deterministic calibration/test split: first 20 per category = cal."""
    cal, test = [], []
    seen = {c: 0 for c in CATEGORIES}
    for idx, p in enumerate(prompts):
        seen[p["category"]] += 1
        (cal if seen[p["category"]] <= n_cal_per_category else test).append(idx)
    return cal, test


def select_donor_indices(prompts, recipient_indices):
    """For each recipient (same category, different expected answer),
    pick the next prompt cyclically within its category with a different
    normalized expected answer. Deterministic."""
    by_cat = {c: [i for i, p in enumerate(prompts) if p["category"] == c]
              for c in CATEGORIES}
    donors = {}
    for r in recipient_indices:
        cat = prompts[r]["category"]
        lst = by_cat[cat]
        pos = lst.index(r)
        for step in range(1, len(lst)):
            d = lst[(pos + step) % len(lst)]
            if normalize_answer(prompts[d]["expected"]) != \
                    normalize_answer(prompts[r]["expected"]):
                donors[r] = d
                break
        else:
            raise ValueError(f"no donor with different answer for {r}")
    return donors


def donor_subset(prompts, n_per_category=(11, 11, 10)):
    """Recipients: first n prompts per category (arithmetic/logic/factual)."""
    out = []
    seen = {c: 0 for c in CATEGORIES}
    quota = dict(zip(CATEGORIES, n_per_category))
    for idx, p in enumerate(prompts):
        if seen[p["category"]] < quota[p["category"]]:
            out.append(idx)
            seen[p["category"]] += 1
    return out


def frames_subsample(prompts, n_per_category=8):
    out, seen = [], {c: 0 for c in CATEGORIES}
    for idx, p in enumerate(prompts):
        if seen[p["category"]] < n_per_category:
            out.append(idx)
            seen[p["category"]] += 1
    return out
