"""exp596: follow-up to exp595 (transfer B x G, Hawkes).

eta -> 0.99: cluster median stays 2 while mean and size-biased median
explode; Fano window-dependence steepens. Omori power-law kernel
(theta=0.5, c=0.1, same eta=0.9): heavy delay tail vs immediate
excitation -- which way does Fano(T) bend at short/long windows?
"""
import bisect
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp595_transfer_bg_hawkes import cluster_size, fano, hawkes_window


def borel_cdf_table(eta, tail=1e-9, smax=3000000):
    """CDF by recurrence P(s+1)=P(s)*eta*e^-eta*(1+1/s)^(s-1)."""
    p = math.exp(-eta)
    cdf = [p]
    s = 1
    while cdf[-1] < 1.0 - tail and s < smax:
        p *= eta * math.exp(-eta) * math.exp((s - 1) * math.log1p(1.0 / s))
        cdf.append(cdf[-1] + p)
        s += 1
    return cdf


def main():
    # eta=0.99 cluster sizes via exact Borel inverse CDF (branching MC at
    # mean 100 x 200k would be 20M nodes; distribution is known exactly).
    eta = 0.99
    cdf = borel_cdf_table(eta)
    print(f"Borel eta={eta} table_len={len(cdf)} cdf_end={cdf[-1]:.12f} "
          f"P(S<=2)={cdf[1]:.4f}")
    rng = random.Random(59601)
    sizes = [bisect.bisect_left(cdf, rng.random()) + 1 for _ in range(200000)]
    tot = sum(sizes)
    acc = 0
    sb_med = None
    for s in sorted(sizes):
        acc += s
        if acc >= tot / 2:
            sb_med = s
            break
    print(f"cluster eta=0.99 n=200000: mean={statistics.mean(sizes):.2f} "
          f"median={statistics.median(sizes)} sb_mean={sum(s*s for s in sizes)/tot:.1f} "
          f"sb_median={sb_med} max={max(sizes)}")
    # Cross-check inverse-CDF sampler against branching at eta=0.9 (small n)
    cdf9 = borel_cdf_table(0.9)
    rng = random.Random(59602)
    s_inv = [bisect.bisect_left(cdf9, rng.random()) + 1 for _ in range(50000)]
    rng = random.Random(59603)
    s_br = [cluster_size(rng, 0.9) for _ in range(50000)]
    print(f"sampler check eta=0.9: inverse mean={statistics.mean(s_inv):.3f} "
          f"median={statistics.median(s_inv)} | branching mean={statistics.mean(s_br):.3f} "
          f"median={statistics.median(s_br)}")
    # eta=0.99 window Fano (T=100, burn=500, reps=60)
    rng = random.Random(59611)
    c10, c100 = [], []
    for _ in range(60):
        counts, _, _ = hawkes_window(rng, 0.99, 1.0, 100, 500, [10, 100])
        c10.append(counts[0])
        c100.append(counts[1])
    print(f"[eta0.99] window=10 mean={statistics.mean(c10):.1f} Fano={fano(c10)[0]:.1f} "
          f"split={fano(c10[:30])[0]:.1f}/{fano(c10[30:])[0]:.1f}")
    print(f"[eta0.99] window=100 mean={statistics.mean(c100):.1f} Fano={fano(c100)[0]:.1f} "
          f"split={fano(c100[:30])[0]:.1f}/{fano(c100[30:])[0]:.1f}")
    # Omori power-law kernel, eta=0.9, theta=0.5, c=0.1
    theta, c = 0.5, 0.1

    def omori_delay(r):
        return c * (r.random() ** (-1.0 / theta) - 1.0)

    rng = random.Random(59612)
    windows = [10, 100, 1000]
    all_counts = [[] for _ in windows]
    for _ in range(150):
        counts, _, _ = hawkes_window(rng, 0.9, 1.0, 1000, 1000, windows,
                                     delay=omori_delay)
        for i, cnt in enumerate(counts):
            all_counts[i].append(cnt)
    for w, cs in zip(windows, all_counts):
        half = len(cs) // 2
        print(f"[Omori] window={w} mean={statistics.mean(cs):.2f} "
              f"median={statistics.median(cs):.1f} Fano={fano(cs)[0]:.3f} "
              f"split={fano(cs[:half])[0]:.2f}/{fano(cs[half:])[0]:.2f}")
    # Cluster-size kernel invariance is structural (size depends on eta
    # only); verify Borel identities at eta=0.9 as the invariant check.
    print(f"Borel eta=0.9 P(S=1)={math.exp(-0.9):.4f} mean={1/0.1:.1f} "
          f"(delay distribution does not enter cluster size)")


if __name__ == "__main__":
    main()
