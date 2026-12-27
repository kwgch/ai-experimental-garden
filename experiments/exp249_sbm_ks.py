"""Exp249: SBM weak recovery and the Kesten-Stigum threshold.

Two communities, p_in=a/n, p_out=b/n, mean degree d=(a+b)/2 (equal sizes),
SNR=(a-b)^2/(4d).  Weak recovery is possible iff SNR>1 (Kesten-Stigum).
Methods: Bethe-Hessian H(r)=(r^2-1)I-rA+D with r=sqrt(d) (smallest
eigenvector sign), adjacency second eigenvector sign (localizes on
high-degree nodes in the sparse regime), degree alone (uninformative at
equal sizes), and an oracle that sees neighbours' true labels
(accuracy Phi(sqrt(SNR)) even below threshold).
"""
import math
import statistics
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


def snr_to_ab(d, snr):
    diff = math.sqrt(4.0 * d * snr)
    return d + diff / 2.0, d - diff / 2.0


def sign_accuracy(scores, labels):
    pred = (scores > 0).astype(int)
    acc = float(np.mean(pred == labels))
    return max(acc, 1.0 - acc)


def classify(A, labels, d_target):
    """A: dense 0/1 adjacency (no self loops). Returns dict of accuracies."""
    n = len(labels)
    deg = A.sum(axis=1)
    Asp = sparse.csr_matrix(A.astype(float))
    # Adjacency: two largest algebraic eigenvalues, take the second.
    vals, vecs = eigsh(Asp, k=2, which="LA", tol=1e-4, maxiter=5000)
    order = np.argsort(vals)[::-1]
    lam2 = float(vals[order[1]])
    adj_acc = sign_accuracy(vecs[:, order[1]], labels)
    # Bethe-Hessian: the smallest eigenvector is the trivial (all-same-sign)
    # one; the informative eigenvector is the second smallest.  Smoke run
    # caught this (accuracy exactly 0.5, one-class recalls); both
    # eigenvalues are reported so the literal prediction stays checkable.
    r = math.sqrt(d_target)
    H = (sparse.diags(deg + r * r - 1.0) - r * Asp).tocsr()
    hvals, hvecs = eigsh(H, k=3, which="SA", tol=1e-4, maxiter=5000)
    order_h = np.argsort(hvals)
    j = int(order_h[1])
    bh_acc = sign_accuracy(hvecs[:, j], labels)
    # Degree, fixed orientation (high degree -> label 0): no sign alignment.
    deg_pred = (deg <= np.median(deg)).astype(int)
    deg_acc = float(np.mean(deg_pred == labels))
    # Oracle: majority of neighbours' true labels.
    signed = np.where(labels == 0, 1.0, -1.0)
    score = A @ signed
    oracle_pred = np.where(score > 0, 0,
                           np.where(score < 0, 1, np.arange(n) % 2))
    oracle_acc = float(np.mean(oracle_pred == labels))
    # BH recall per label under best sign alignment.
    pred = (hvecs[:, j] > 0).astype(int)
    if np.mean(pred == labels) < 0.5:
        pred = 1 - pred
    rec = [float(np.mean(pred[labels == c] == c)) for c in (0, 1)]
    return {"bh": bh_acc, "adj": adj_acc, "deg": deg_acc,
            "oracle": oracle_acc, "bh_eigmin": float(hvals[order_h[0]]),
            "bh_eig2": float(hvals[j]),
            "adj_lam2": lam2, "rec0": rec[0], "rec1": rec[1]}


def trial(rng, n, a, b, frac0=0.5):
    n0 = int(round(n * frac0))
    labels = np.array([0] * n0 + [1] * (n - n0))
    same = labels[:, None] == labels[None, :]
    P = np.where(same, a / n, b / n)
    U = rng.random((n, n))
    A = (U < P).astype(float)
    A = np.triu(A, 1)
    A = A + A.T
    d_target = float(A.sum() / n)
    return classify(A, labels, d_target)


def run(label, seed, trials, n, d, snr, frac0=0.5):
    a, b = snr_to_ab(d, snr)
    rng = np.random.default_rng(seed)
    rows = [trial(rng, n, a, b, frac0) for _ in range(trials)]
    parts = []
    for key in ["bh", "adj", "deg", "oracle", "bh_eigmin", "bh_eig2", "adj_lam2",
                "rec0", "rec1"]:
        vals = [r[key] for r in rows]
        m = statistics.mean(vals)
        se = statistics.pstdev(vals) / math.sqrt(len(vals))
        parts.append(f"{key}={m:.4f}(SE{se:.4f},med{statistics.median(vals):.4f})")
    print(f"{label} n={n} d={d} snr={snr} a={a:.3f} b={b:.3f} "
          f"frac0={frac0} trials={trials}: " + " ".join(parts), flush=True)
    return rows


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = max(3, int(30 * scale))
    n = 1000
    for i, snr in enumerate([0.5, 1.0, 1.5, 2.0, 4.0]):
        run(f"snr{snr}", 249001 + i, t, n, 10.0, snr)
    run("snr2-altseed", 249101, t, n, 10.0, 2.0)
    run("robust-d5-snr2", 249201, t, n, 5.0, 2.0)
    run("robust-d20-snr2", 249202, t, n, 20.0, 2.0)
    run("robust-unequal70-snr2", 249203, t, n, 10.0, 2.0, frac0=0.7)


if __name__ == "__main__":
    main()
