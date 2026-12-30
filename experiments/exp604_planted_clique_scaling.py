"""exp604: planted clique scaling + cleanup amplification.

- overlap^2 at k=1.2sqrt(n) / 0.8sqrt(n) across n=400..6400 (BBP sharpening)
- cleanup: spectral top-k candidate set T, re-rank by neighbours inside T
- degree top-k recall at fixed k=1.6sqrt(n) across n (threshold z grows)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp603_planted_clique import gen, leading, summ  # noqa: E402


def cleanup_recall(C, p, v, k, mask):
    """Candidate T = spectral top-k; score = neighbours in T; re-rank top-k."""
    n = C.shape[0]
    A = C + np.float32(p)
    np.fill_diagonal(A, 0.0)
    T = np.argsort(-v)[:k]
    inT = np.zeros(n, dtype=bool)
    inT[T] = True
    score = A[:, inT].sum(axis=1)
    # tie-break by spectral coordinate to avoid arbitrary index order
    order = np.lexsort((-v, -score))
    top = order[:k]
    return float(mask[top].mean())


def trial2(n, k, rng, p=0.5):
    C, deg, mask = gen(n, k, p=p, rng=rng)
    lam, v = leading(C, rng)
    u = mask / np.sqrt(k)
    ov2 = float((v @ u) ** 2)
    rec_spec = float(mask[np.argsort(-v)[:k]].mean())
    rec_deg = float(mask[np.argsort(-deg)[:k]].mean())
    rec_clean = cleanup_recall(C, p, v, k, mask)
    return dict(lam=lam, ov2=ov2, rec_spec=rec_spec, rec_deg=rec_deg,
                rec_clean=rec_clean, exact_clean=float(rec_clean == 1.0))


def run(label, n, k, reps, seed):
    rng = np.random.default_rng(seed)
    rows = [trial2(n, k, rng) for _ in range(reps)]
    parts = []
    for key in ("lam", "ov2", "rec_spec", "rec_deg", "rec_clean", "exact_clean"):
        m, med, se = summ(rows, key)
        parts.append(f"{key} mean={m:.4f} med={med:.4f} se={se:.4f}")
    print(label, f"n={n} k={k} reps={reps}", " | ".join(parts), flush=True)


def main():
    run("1.2sqrt", 400, 24, 60, 60400)
    run("0.8sqrt", 400, 16, 60, 60401)
    run("1.6sqrt degree", 400, 32, 60, 60402)
    run("cleanup k=48", 1600, 48, 40, 60403)
    run("cleanup k=40", 1600, 40, 40, 60404)
    run("1.2sqrt", 6400, 96, 16, 60405)
    run("0.8sqrt", 6400, 64, 16, 60406)
    run("1.6sqrt degree", 6400, 128, 16, 60407)


if __name__ == "__main__":
    main()
