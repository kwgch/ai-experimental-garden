"""exp740: pooling sweep - scaling, binary splitting, dilution sensitivity."""
import math, random

def expected(p, k):
    return 1.0 / k + 1.0 - (1.0 - p) ** k

def optimal(p, kmax=500):
    return min((expected(p, k), k) for k in range(1, kmax + 1))

def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def split_tests(members):
    """Hierarchical binary splitting; members = list of bool. Returns test count."""
    if not any(members):
        return 1
    if len(members) == 1:
        return 1
    h = len(members) // 2
    return 1 + split_tests(members[:h]) + split_tests(members[h:])

def dilution(p=0.01, k=11, mu=5.0, sigma=1.0, log_thr=3.5, reps=200000, seed=740):
    """Viral load log10~N(mu,sigma); pooled conc = mean load; detect if > thr.
    Returns (individual sensitivity, singleton-pool sensitivity, missed fraction
    of infected under Dorfman k)."""
    rng = random.Random(seed)
    thr = 10.0 ** log_thr
    indiv_sens = 1.0 - norm_cdf((log_thr - mu) / sigma)
    singleton_sens = 1.0 - norm_cdf((log_thr + math.log10(k) - mu) / sigma)
    infected = missed = 0
    for _ in range(reps):
        loads = []
        for _ in range(k):
            if rng.random() < p:
                loads.append(10.0 ** rng.gauss(mu, sigma))
            else:
                loads.append(0.0)
        n_inf = sum(1 for x in loads if x > 0)
        if n_inf == 0:
            continue
        infected += n_inf
        if sum(loads) / k <= thr:
            missed += n_inf  # pool negative: all infected in it missed
    return indiv_sens, singleton_sens, missed / infected

def main():
    print("scaling sweep:")
    pts = []
    for p in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
        e, k = optimal(p)
        print(f"  p={p:<7} k*={k:3d} E*={e:.4f} E*/(2sqrtp)={e/(2*math.sqrt(p)):.3f} k*sqrtp={k*math.sqrt(p):.3f}")
        if 0.001 <= p <= 0.1:
            pts.append((math.log(p), math.log(k)))
    n = len(pts); mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    print(f"  log-log slope k* vs p (0.001-0.1): {slope:.3f}")
    rng = random.Random(741)
    for k0 in (8, 16, 32, 64):
        reps = 60000
        tot = sum(split_tests([rng.random() < 0.01 for _ in range(k0)]) for _ in range(reps))
        print(f"binary splitting k0={k0}: E/person={tot/reps/k0:.4f} (Dorfman opt 0.1956)")
    for k in (5, 11, 20):
        ind, sing, miss = dilution(k=k)
        print(f"dilution k={k}: indiv sens={ind:.3f} singleton-pool sens={sing:.3f} "
              f"missed fraction of infected={miss:.3f}")
    # false positives
    for f in (0.0, 0.005, 0.01, 0.02):
        q = 1.0 - 0.99 ** 11
        q_eff = 1.0 - (1.0 - q) * (1.0 - f)
        e = 1 / 11 + q_eff
        print(f"false-positive f={f}: E_k11={e:.4f} ratio_to_clean={e/expected(0.01,11):.3f}")

if __name__ == "__main__":
    main()
