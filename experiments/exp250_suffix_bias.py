"""Exp250: adjacent-suffix LCP of biased binary strings (follow-up 247).

Mean adjacent LCP = sum_k P(LCP>=k) and P(LCP>=k) = 1 - D_k/n where D_k
is the number of distinct k-mers (occupancy identity).  With word
probabilities p^j (1-p)^(k-j), E[D_k] = sum_j C(k,j)(1-exp(-n p_w)),
giving a parameter-free prediction for the mean.  The maximum (longest
repeated substring) instead follows the pair threshold
ln C(n,2)/(-ln q), q=p^2+(1-p)^2 (Renyi side), while ln n/H(p)
(Shannon side) misses the mean by an offset that changes sign in p.
Suffix array / Kasai reused from exp247.
"""
import importlib.util
import math
import statistics
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "exp247_suffix_lcp", Path(__file__).with_name("exp247_suffix_lcp.py"))
_e247 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e247)
trial_stats = _e247.trial_stats
brute_lcp = _e247.brute_lcp


def occupancy_mean(n, p):
    """Predicted mean adjacent LCP from the occupancy identity."""
    total = 0.0
    for k in range(1, 500):
        distinct = 0.0
        for j in range(k + 1):
            logpw = j * math.log(p) + (k - j) * math.log(1.0 - p)
            x = n * math.exp(logpw)
            distinct += math.comb(k, j) * (-math.expm1(-x))
        term = 1.0 - distinct / n
        total += term
        if k > 60 and term < 1e-9:
            break
    return total


def pair_threshold(n, p):
    q = p * p + (1.0 - p) ** 2
    return math.log(n * (n - 1) / 2.0) / (-math.log(q))


def entropy_nats(p):
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def run(label, seed, trials, n, p):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = [_e247.trial_stats(rng, n, 2, p_one=p) for _ in range(trials)]
    occ = occupancy_mean(n, p)
    shannon = math.log(n) / entropy_nats(p)
    parts = []
    for key in ["mean", "median", "max", "pair_mean"]:
        vals = [r[key] for r in rows]
        m = statistics.mean(vals)
        se = statistics.pstdev(vals) / math.sqrt(len(vals))
        parts.append(f"{key}={m:.4f}(SE{se:.4f},sd{statistics.pstdev(vals):.4f},"
                     f"med{statistics.median(vals):.4f})")
    mean_obs = statistics.mean(r["mean"] for r in rows)
    print(f"{label} n={n} p={p} trials={trials}: " + " ".join(parts) +
          f" occupancy_pred={occ:.4f} lnn_over_H={shannon:.4f} "
          f"offset_obs={mean_obs - shannon:+.4f} "
          f"pair_threshold={pair_threshold(n, p):.3f}", flush=True)
    return rows


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = max(2, int(24 * scale))
    n = 65536
    for i, p in enumerate([0.5, 0.6, 0.7, 0.8, 0.9]):
        run(f"p{p}", 250001 + i, t, n, p)
    run("p0.9-altseed", 250101, t, n, 0.9)


if __name__ == "__main__":
    main()
