"""exp655 transfer HxC: pulse-coupled (firefly/Peskin) oscillators.

N oscillators, phase in [0,1), speed v_i. When one reaches phase 1 it
fires, resets to 0, and every not-yet-fired oscillator gets +eps/N phase.
Those pushed to >=1 fire in the same avalanche (each firing adds eps/N
to the remaining). Sync = an avalanche of size N. Cycles = firings/N.
"""
import random
import statistics
import sys


def simulate_one(n=100, eps=0.2, delta=0.0, max_cycles=200, rng=None,
                 phases=None, speeds=None):
    rng = rng or random.Random(0)
    p = list(phases) if phases is not None else [rng.random() for _ in range(n)]
    v = list(speeds) if speeds is not None else [
        1.0 + rng.uniform(-delta, delta) for _ in range(n)]
    boost = eps / n
    firings = 0
    t = 0.0
    max_avalanche = 0
    while firings < max_cycles * n:
        dt = min((1.0 - p[i]) / v[i] for i in range(n))
        t += dt
        for i in range(n):
            p[i] += v[i] * dt
        # Avalanche: each firing adds `boost` to all unfired, i.e. a
        # cumulative boost; unfired sorted by phase fire in order while
        # p_j + cumulative_boost >= 1. Equivalent to per-firing updates.
        order = sorted(range(n), key=lambda i: -p[i])
        size = 0
        cumulative = 0.0
        while size < n and p[order[size]] + cumulative >= 1.0 - 1e-12:
            size += 1
            cumulative += boost
        for i in order[:size]:
            p[i] = 0.0
        for i in order[size:]:
            p[i] += cumulative
        firings += size
        max_avalanche = max(max_avalanche, size)
        if size == n:
            return {"synced": True, "cycles": firings / n, "t": t,
                    "max_avalanche_frac": 1.0}
    return {"synced": False, "cycles": None, "t": t,
            "max_avalanche_frac": max_avalanche / n}


def run_condition(label, reps=200, seed=655, **kw):
    rng = random.Random(seed)
    res = [simulate_one(rng=rng, **kw) for _ in range(reps)]
    synced = [r for r in res if r["synced"]]
    cyc = [r["cycles"] for r in synced]
    out = {"label": label, "reps": reps, "sync_rate": len(synced) / reps,
           "max_avalanche_frac_median": statistics.median(
               r["max_avalanche_frac"] for r in res)}
    if cyc:
        out.update(cycles_mean=statistics.mean(cyc),
                   cycles_median=statistics.median(cyc),
                   cycles_sd=statistics.pstdev(cyc) if len(cyc) > 1 else 0.0,
                   cycles_p90=sorted(cyc)[int(0.9 * (len(cyc) - 1))])
    print(out, flush=True)
    return out


def main():
    smoke = "--smoke" in sys.argv
    reps = 20 if smoke else 200
    run_condition("eps0.2", reps=reps, seed=1, eps=0.2)
    run_condition("eps0", reps=reps, seed=2, eps=0.0, max_cycles=20)
    run_condition("eps0.02", reps=reps, seed=3, eps=0.02)
    run_condition("eps0.2_delta0.05", reps=reps, seed=4, eps=0.2, delta=0.05)


if __name__ == "__main__":
    main()
