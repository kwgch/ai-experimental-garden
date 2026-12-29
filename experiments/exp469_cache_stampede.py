"""exp469: cache stampede -- coalescing vs jitter vs recompute tail.

One hot key expires at t=0. Arrivals Poisson rate lam. A recompute takes
duration D (mean 1). Policies:
- none: every arrival while expired triggers its own recompute; epoch ends
  at the first completion (arrivals after that hit the fresh value).
- singleflight: one recompute, waiters wait for it.
- SWR (stale-while-revalidate): one background recompute, arrivals serve
  stale instantly.
Questions: (1) recomputes/epoch vs lam (theory 1+lam*E[D] for det D);
(2) does the *lower* tail of D (min-completion statistics) cut the stampede
at fixed mean D -- alternative mechanism is mean-field 1+lam*E[D] for all
distributions; (3) synchronized expiry of K keys: TTL jitter W vs peak
backend concurrency; (4) singleflight leader failure: secondary stampede
if waiters retry uncoalesced; (5) robustness: batch arrivals, common
slow factor correlating D across triggers.
Latency convention: a request that triggers its own recompute waits its
own D; singleflight waiters wait the residual.
"""
import random, math, statistics, sys

def draw_D(kind, rng):
    if kind == "det": return 1.0
    if kind == "exp": return rng.expovariate(1.0)
    if kind == "ln1": return math.exp(rng.gauss(-0.5, 1.0))
    if kind == "ln2": return math.exp(rng.gauss(-2.0, 2.0))
    if kind == "pareto1.5":  # mean 1, floor xm=1/3
        return (1.0 / 3.0) * rng.random() ** (-1.0 / 1.5)
    raise ValueError(kind)

def epoch_none(lam, kind, rng, batch=1, common_sigma=0.0):
    """Return (n_recomputes, total_work, mean_latency_of_arrivals_in_epoch)."""
    factor = math.exp(rng.gauss(-common_sigma**2 / 2, common_sigma)) if common_sigma else 1.0
    t = 0.0
    first_completion = None
    count = 0; work = 0.0; lat = []
    # first arrival at t=0 (epoch starts at expiry, conditioned on arrival)
    pending = batch
    while True:
        for _ in range(pending):
            d = draw_D(kind, rng) * factor
            count += 1; work += d; lat.append(d)
            c = t + d
            if first_completion is None or c < first_completion:
                first_completion = c
        # next arrival batch
        t += rng.expovariate(lam / batch)
        if t >= first_completion:
            break
        pending = batch
    return count, work, statistics.mean(lat)

def epoch_singleflight(lam, kind, rng, fail_p=0.0, coalesce_retry=True):
    """Waiters arrive during leader recompute. Leader may fail after D;
    then waiters retry: coalesced (one new leader) or all at once."""
    total = 0; t_waiters = 0
    while True:
        d = draw_D(kind, rng); total += 1
        # arrivals during d
        n_wait = 0; t = rng.expovariate(lam)
        while t < d:
            n_wait += 1; t += rng.expovariate(lam)
        t_waiters = n_wait
        if rng.random() >= fail_p:
            return total, t_waiters
        if coalesce_retry:
            continue
        total += n_wait  # every waiter fires its own recompute
        return total, t_waiters

def peak_concurrency(K, W, rng, D=1.0):
    """K keys expire uniform in [0,W] (W=0: all at 0), each one recompute
    of length D (singleflight per key). Peak concurrent recomputes."""
    starts = sorted(rng.uniform(0, W) if W else 0.0 for _ in range(K))
    ends = sorted(s + D for s in starts)
    i = j = 0; cur = peak = 0
    events = sorted([(s, 1) for s in starts] + [(e, -1) for e in ends],
                    key=lambda x: (x[0], x[1]))
    for _, delta in events:
        cur += delta; peak = max(peak, cur)
    return peak

def mean_ci(xs):
    m = statistics.mean(xs)
    se = statistics.pstdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se

def main():
    smoke = "--smoke" in sys.argv
    R = 300 if smoke else 4000
    print("== 1. recomputes/epoch vs lam, det D=1 (theory none=1+lam) ==")
    for lam in [0.1, 1, 10, 100]:
        rng = random.Random(1)
        cs = [epoch_none(lam, "det", rng)[0] for _ in range(R)]
        m, se = mean_ci(cs)
        print(f"lam={lam}: none mean={m:.2f} se={se:.3f} theory={1+lam} singleflight=1")
    print("== 2. D distribution at fixed mean 1: min-completion cuts stampede? ==")
    for lam in [10, 100]:
        for kind in ["det", "pareto1.5", "exp", "ln1", "ln2"]:
            rng = random.Random(2)
            res = [epoch_none(lam, kind, rng) for _ in range(R)]
            cm, cse = mean_ci([r[0] for r in res])
            wm, _ = mean_ci([r[1] for r in res])
            lm, _ = mean_ci([r[2] for r in res])
            print(f"lam={lam} {kind}: count={cm:.2f}±{cse:.2f} work={wm:.1f} "
                   f"mean_lat={lm:.3f} meanfield={1+lam}")
    print("== 3. K=200 keys sync expiry, jitter W, peak concurrency (D=1) ==")
    for W in [0, 1, 10, 100]:
        rng = random.Random(3)
        ps = [peak_concurrency(200, W, rng) for _ in range(200 if smoke else 2000)]
        m, se = mean_ci(ps)
        print(f"W={W}: peak mean={m:.1f} se={se:.2f} max={max(ps)} mean_conc={200/max(W,1) if W else 200:.1f}")
    print("== 4. singleflight leader failure p=0.1, lam=100, det D ==")
    for coalesce in [True, False]:
        rng = random.Random(4)
        ts = [epoch_singleflight(100, "det", rng, 0.1, coalesce)[0]
              for _ in range(R)]
        m, se = mean_ci(ts)
        print(f"coalesce_retry={coalesce}: total recomputes mean={m:.2f} se={se:.3f} "
              f"p99={sorted(ts)[int(0.99*len(ts))]}")
    print("== 5. robustness: batch arrivals B=10; common slow factor sigma=1 (ln2 D, lam=100) ==")
    rng = random.Random(5)
    cs = [epoch_none(100, "det", rng, batch=10)[0] for _ in range(R)]
    m, se = mean_ci(cs); print(f"batch10 det lam100: count={m:.2f}±{se:.2f} sd={statistics.pstdev(cs):.1f}")
    rng = random.Random(6)
    cs = [epoch_none(100, "det", rng)[0] for _ in range(R)]
    print(f"batch1 det lam100: sd={statistics.pstdev(cs):.1f}")
    for sig in [0.0, 1.0]:
        rng = random.Random(7)
        cs = [epoch_none(100, "ln2", rng, common_sigma=sig)[0] for _ in range(R)]
        m, se = mean_ci(cs); print(f"ln2 common_sigma={sig}: count={m:.2f}±{se:.2f}")

if __name__ == "__main__":
    main()
