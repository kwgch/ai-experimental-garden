"""exp595: transfer B x G to Hawkes self-exciting process.

Branching representation: immigrants Poisson(mu), each event has
Poisson(eta) children with Exp(beta) delays. Cluster size is Borel(eta).
Motif B (summary separation, exp557/563) + G (extremal dominance):
typical cluster median 2 / mean 10, but a typical event lives in a
size-biased cluster of mean 100. Window Fano factor grows with window
length (correlation time 1/(beta(1-eta))); a static gamma-Cox process
matched at T=1000 separates sharply at T=10 (alternative mechanism,
cf. exp593 clustering = heterogeneity).
"""
import math
import random
import statistics


def poisson_small(rng, lam):
    """Knuth sampler, lam <= ~30 (chunked by caller for large lam)."""
    limit = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def poisson_chunked(rng, lam):
    total = 0
    while lam > 20.0:
        total += poisson_small(rng, 20.0)
        lam -= 20.0
    if lam > 0:
        total += poisson_small(rng, lam)
    return total


def cluster_size(rng, eta):
    """Total progeny of one immigrant (Poisson(eta) offspring)."""
    size = 0
    stack = 1
    while stack:
        stack -= 1
        size += 1
        stack += poisson_small(rng, eta)
    return size


def borel_pmf(eta, s):
    return math.exp((s - 1) * math.log(eta * s) - eta * s - math.lgamma(s + 1))


def borel_stats(eta, smax=20000):
    ps = [borel_pmf(eta, s) for s in range(1, smax + 1)]
    mean = sum((i + 1) * p for i, p in enumerate(ps))
    cdf = 0.0
    median = None
    for i, p in enumerate(ps):
        cdf += p
        if median is None and cdf >= 0.5:
            median = i + 1
    sb_cdf = 0.0
    sb_median = None
    for i, p in enumerate(ps):
        sb_cdf += (i + 1) * p / mean
        if sb_median is None and sb_cdf >= 0.5:
            sb_median = i + 1
    return dict(total=sum(ps), mean=mean, median=median, p1=ps[0],
                sb_mean=sum((i + 1) ** 2 * p for i, p in enumerate(ps)) / mean,
                sb_median=sb_median)


def hawkes_window(rng, eta, beta, T, burn, windows, mu=1.0, delay=None):
    """One stationary realization; counts in nested windows [0,w].

    Immigrants on [-burn, T]; descendants pruned beyond T (delays > 0).
    delay(rng) overrides Exp(beta) child delay (e.g. Omori in exp596).
    Returns (counts list, immigrants_in_window, max_cluster_share).
    """
    counts = [0] * len(windows)
    immigrants_in = 0
    max_cluster = 0
    t = -burn
    while True:
        t += rng.expovariate(mu)
        if t > T:
            break
        if t >= 0:
            immigrants_in += 1
        cluster_in = 0
        stack = [t]
        while stack:
            x = stack.pop()
            if 0.0 <= x <= T:
                cluster_in += 1
                for i, w in enumerate(windows):
                    if x < w:
                        counts[i] += 1
            for _ in range(poisson_small(rng, eta)):
                y = x + (delay(rng) if delay else rng.expovariate(beta))
                if y <= T:
                    stack.append(y)
        if cluster_in > max_cluster:
            max_cluster = cluster_in
    total = counts[-1] if windows[-1] == T else None
    share = (max_cluster / total) if total else float("nan")
    return counts, immigrants_in, share


def fano(counts):
    m = statistics.mean(counts)
    return statistics.pvariance(counts) / m, m


def run_condition(label, eta, beta, T, burn, reps, seed, windows=(10, 100, 1000)):
    rng = random.Random(seed)
    all_counts = [[] for _ in windows]
    imm_frac = []
    shares = []
    for _ in range(reps):
        counts, imm, share = hawkes_window(rng, eta, beta, T, burn, list(windows))
        for i, c in enumerate(counts):
            all_counts[i].append(c)
        if counts[-1]:
            imm_frac.append(imm / counts[-1])
            shares.append(share)
    print(f"[{label}] eta={eta} beta={beta} T={T} reps={reps} seed={seed}")
    for w, cs in zip(windows, all_counts):
        f, m = fano(cs)
        half = len(cs) // 2
        f1, _ = fano(cs[:half])
        f2, _ = fano(cs[half:])
        print(f"  window={w} mean={m:.2f} median={statistics.median(cs):.1f} "
              f"Fano={f:.3f} split_half_Fano={f1:.2f}/{f2:.2f}")
    if imm_frac:
        print(f"  immigrant_frac mean={statistics.mean(imm_frac):.4f} "
              f"max_cluster_share mean={statistics.mean(shares):.4f} "
              f"median={statistics.median(shares):.4f}")
    return all_counts


def main():
    # Exact Borel reference
    for eta in (0.5, 0.9):
        print(f"Borel eta={eta}: {borel_stats(eta)}")
    # Cluster size MC
    for eta, n, seed in ((0.9, 200000, 59501), (0.5, 100000, 59502)):
        rng = random.Random(seed)
        sizes = [cluster_size(rng, eta) for _ in range(n)]
        sb_mean = sum(s * s for s in sizes) / sum(sizes)
        # size-biased median from empirical distribution
        sizes_sorted = sorted(sizes)
        tot = sum(sizes)
        acc = 0
        sb_med = None
        for s in sizes_sorted:
            acc += s
            if acc >= tot / 2:
                sb_med = s
                break
        print(f"cluster MC eta={eta} n={n}: mean={statistics.mean(sizes):.4f} "
              f"median={statistics.median(sizes)} p1={sum(1 for s in sizes if s == 1) / n:.4f} "
              f"sb_mean={sb_mean:.2f} sb_median={sb_med} max={max(sizes)} "
              f"singleton_event_frac={sum(1 for s in sizes if s == 1) / tot:.4f}")
    # Window counts: main, robustness beta=5, eta=0.5
    run_condition("main", 0.9, 1.0, 1000, 300, 400, 59511)
    run_condition("beta5", 0.9, 5.0, 1000, 100, 400, 59512)
    run_condition("eta0.5", 0.5, 1.0, 1000, 100, 400, 59513)
    # Alternative mechanism: gamma-Cox matched to Fano=99 at T=1000.
    # Lambda=10, Var(rate)=0.98 -> Fano(T)=1+0.098*T.
    rng = random.Random(59514)
    lam_mean, var_rate = 10.0, 0.98
    shape = lam_mean ** 2 / var_rate
    scale = var_rate / lam_mean
    c10, c100 = [], []
    for _ in range(400):
        rate = rng.gammavariate(shape, scale)
        a = poisson_chunked(rng, rate * 10)
        b = poisson_chunked(rng, rate * 90)
        c10.append(a)
        c100.append(a + b)
    print(f"[gamma-Cox] window=10 mean={statistics.mean(c10):.2f} Fano={fano(c10)[0]:.3f}")
    print(f"[gamma-Cox] window=100 mean={statistics.mean(c100):.2f} Fano={fano(c100)[0]:.3f}")


if __name__ == "__main__":
    main()
