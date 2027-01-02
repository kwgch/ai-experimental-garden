#!/usr/bin/env python3
"""exp844: Baum-Sweet scaling follow-up (transfer B x J).

k sweep 12..28: density and mean gap move exponentially while the
median gap is conjectured bounded; maximal gap follows 2^(k-3)+1
(forbidden prefix 101 cylinder). Definition variant at k=24: exempt
the trailing zero block from the odd-length rule.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp843_baum_sweet import fib, gap_stats, generate  # noqa: E402


def scaling(ks=(12, 16, 20, 24, 28)):
    rows = {}
    for k in ks:
        values = generate(k)
        st = gap_stats(values)
        rows[k] = {
            "count": st["count"],
            "fib": fib(k + 2),
            "density": st["count"] / 2 ** k,
            "mean_gap": st["mean_gap"],
            "median_gap": st["median_gap"],
            "p90_gap": st["p90_gap"],
            "p99_gap": st["p99_gap"],
            "max_gap": st["max_gap"],
            "max_gap_at": st["max_gap_at"],
            "gap1_fraction": st["gap1_fraction"],
        }
    return rows


def main():
    rows = scaling()
    for k in sorted(rows):
        r = rows[k]
        print(f"k={k} count={r['count']} fib(k+2)={r['fib']} "
              f"density={r['density']:.6f} mean_gap={r['mean_gap']:.3f} "
              f"median_gap={r['median_gap']} p90={r['p90_gap']} "
              f"p99={r['p99_gap']} max_gap={r['max_gap']} "
              f"at={r['max_gap_at']} gap1={r['gap1_fraction']:.4f}",
              flush=True)
    lo, hi = rows[12], rows[28]
    print(f"density ratio d28/d12={hi['density'] / lo['density']:.4f} "
          f"mean ratio={hi['mean_gap'] / lo['mean_gap']:.3f} "
          f"median ratio={hi['median_gap'] / lo['median_gap']:.3f} "
          f"p99 ratio={hi['p99_gap'] / lo['p99_gap']:.3f} "
          f"max/mean k28={hi['max_gap'] / hi['mean_gap']:.1f}", flush=True)
    # definition variant: trailing zero block exempt, k=24
    values = generate(24, exempt_trailing=True)
    st = gap_stats(values)
    print(f"exempt-trailing k=24: count={st['count']} "
          f"mean_gap={st['mean_gap']:.3f} median_gap={st['median_gap']} "
          f"p90={st['p90_gap']} p99={st['p99_gap']} "
          f"max_gap={st['max_gap']} at={st['max_gap_at']}", flush=True)


if __name__ == "__main__":
    main()
