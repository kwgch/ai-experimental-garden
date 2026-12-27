"""Exp252: does the pair-threshold deficit of max adjacent LCP grow in n?

Follow-up to exp250 (Uncertainty252): at p=0.9, n=65536 the longest
repeated substring averaged ~98-101 against the pair (first-moment)
threshold ln C(n,2)/(-ln q) = 108.28, q = p^2+(1-p)^2.  Occurrences of
heavy words clump, so the first-moment threshold overestimates.  Here
n = 4096..262144 at p=0.9 (threshold steps of ln16/(-ln0.82)=13.97 per
4x) plus p=0.8 at the largest n, where exp250 saw deficit ~1.
SA/Kasai and occupancy prediction reused from exp247/exp250.
"""
import importlib.util
import math
import statistics
import sys
from pathlib import Path


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_e247 = _load("exp247_suffix_lcp")
_e250 = _load("exp250_suffix_bias")


def pair_threshold(n, p):
    return _e250.pair_threshold(n, p)


def run(label, seed, trials, n, p):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = [_e247.trial_stats(rng, n, 2, p_one=p) for _ in range(trials)]
    thr = pair_threshold(n, p)
    occ = _e250.occupancy_mean(n, p)
    out = {}
    parts = []
    for key in ["max", "mean", "median"]:
        vals = [r[key] for r in rows]
        m = statistics.mean(vals)
        se = statistics.pstdev(vals) / math.sqrt(len(vals))
        out[key] = m
        parts.append(f"{key}={m:.4f}(SE{se:.4f},sd{statistics.pstdev(vals):.4f},"
                     f"med{statistics.median(vals):.4f})")
    print(f"{label} n={n} p={p} trials={trials}: " + " ".join(parts) +
          f" pair_threshold={thr:.3f} deficit={thr - out['max']:.3f} "
          f"occupancy_pred={occ:.4f} mean_minus_occ={out['mean'] - occ:+.4f}",
          flush=True)
    return out


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda base: max(3, int(base * scale))
    prev = None
    for i, (n, trials) in enumerate([(4096, 96), (16384, 64),
                                     (65536, 48), (262144, 24)]):
        out = run(f"p0.9-n{n}", 252001 + i, t(trials), n, 0.9)
        if prev is not None:
            print(f"  increment_from_prev4x={out['max'] - prev:.3f}",
                  flush=True)
        prev = out["max"]
    run("p0.8-n262144", 252101, t(24), 262144, 0.8)


if __name__ == "__main__":
    main()
