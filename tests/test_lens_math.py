import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopscope.lens_math import (  # noqa: E402
    entropy_of_probs, lens_summary, ridge_dual_predict, softmax,
)


def test_softmax_and_entropy():
    p = softmax([0.0, 0.0, 0.0])
    assert all(abs(x - 1 / 3) < 1e-9 for x in p)
    assert abs(entropy_of_probs(p) - math.log(3)) < 1e-9
    assert entropy_of_probs([1.0, 0.0]) == 0.0


def test_lens_summary():
    s = lens_summary([2.0, 1.0, 0.0, -1.0], correct_token_id=1, k=2)
    assert s["top_ids"][0] == 0
    assert s["correct_rank"] == 1
    assert s["correct_in_top5"] is True
    assert s["correct_in_top1"] is False
    assert 0 < s["correct_prob"] < 1
    s2 = lens_summary([0.0, 5.0], correct_token_id=1)
    assert s2["correct_in_top1"] is True and s2["correct_rank"] == 0


def test_ridge_dual_recovers_linear_map():
    # Y = 2*X0 - X1 + 1 exactly; tiny ridge should approximate it well
    X = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]]
    Y = [[2 * x0 - x1 + 1.0] for x0, x1 in X]
    pred = ridge_dual_predict(X, Y, [[3.0, 1.0]], lam=1e-6)
    assert abs(pred[0][0] - 6.0) < 0.05
