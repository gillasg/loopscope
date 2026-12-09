"""Pure-python lens math (stdlib only, synthetic-testable).

The Colab runner computes logits with torch (norm + lm_head matmul) and
reuses these definitions for softmax/entropy/top-k over plain lists.
"""
import math


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def entropy_of_probs(probs):
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def topk_indices(values, k):
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    return order[:k]


def lens_summary(logits, correct_token_id, k=5):
    """Logit-lens readout for one visit."""
    probs = softmax(logits)
    top = topk_indices(probs, k)
    rank = None
    if correct_token_id is not None:
        # rank (0-based) of correct token, computed without full sort when possible
        cp = probs[correct_token_id]
        rank = sum(1 for p in probs if p > cp)
    return {
        "top_ids": top,
        "top_probs": [probs[i] for i in top],
        "correct_prob": probs[correct_token_id] if correct_token_id is not None else None,
        "correct_rank": rank,
        "correct_in_top1": bool(top and correct_token_id == top[0]),
        "correct_in_top5": bool(correct_token_id in top),
        "entropy": entropy_of_probs(probs),
    }


def solve_linear(A, B):
    """Solve A X = B (lists of lists) by Gauss-Jordan with partial pivoting.
    A: n x n, B: n x m -> X: n x m. For small synthetic systems only."""
    n = len(A)
    m = len(B[0])
    aug = [row[:] + B[i][:] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            raise ValueError("singular matrix")
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def ridge_dual_predict(X_train, Y_train, X_test, lam=None):
    """Ridge regression in dual form: predict Y from X.

    X_train: n x d, Y_train: n x t, X_test: m x d -> m x t predictions.
    Centers by train means; lam defaults to 0.1 * trace(K)/n (K = Xc Xc^T).
    This is the exact method the Colab runner applies per visit with torch
    (batched over visits); here it runs on tiny synthetic systems.
    """
    n = len(X_train)
    d = len(X_train[0])
    x_mean = [sum(X_train[i][j] for i in range(n)) / n for j in range(d)]
    t = len(Y_train[0])
    y_mean = [sum(Y_train[i][j] for i in range(n)) / n for j in range(t)]
    Xc = [[row[j] - x_mean[j] for j in range(d)] for row in X_train]
    Yc = [[row[j] - y_mean[j] for j in range(t)] for row in Y_train]
    K = [[sum(Xc[i][k] * Xc[j][k] for k in range(d)) for j in range(n)]
         for i in range(n)]
    if lam is None:
        lam = 0.1 * (sum(K[i][i] for i in range(n)) / n)
    A = [[K[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
    alpha = solve_linear(A, Yc)  # n x t
    preds = []
    for row in X_test:
        xc = [row[j] - x_mean[j] for j in range(d)]
        Kt = [sum(xc[k] * Xc[i][k] for k in range(d)) for i in range(n)]
        pred = [y_mean[j] + sum(Kt[i] * alpha[i][j] for i in range(n))
                for j in range(t)]
        preds.append(pred)
    return preds
