"""exp390: Pollard rho (Brent) gcd batching optimum (Uncertainty389).
Batch B: accumulate product of |x-y| over B steps, one gcd per batch.
Naive model: gcds ~ E/B, overshoot ~ B/2, cost = E + B/2 + w*E/B,
optimal B* = sqrt(2 w E). E from exp387 Brent coefficient 1.9705*sqrt(p).
Alternative mechanism: batching costs no extra evaluations (overshoot 0).
Centre check: p, q, reps explicit; mean/median of evals separated (Rayleigh-like
tail); paired differences across B on identical (c, x0) with SE.
Robustness: smaller p (~2^18) -> B* should scale as sqrt(E).
"""
import math, os, random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))

def is_prime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1 if i == 2 else 2
    return True

def prime_near(x):
    n = x | 1
    while not is_prime(n):
        n += 2
    return n

def pollard_brent(N, c, x0, B, max_evals=400000):
    """Return (factor, evals, gcds, backtracked) or (None, evals, gcds, backtracked)."""
    evals = gcds = 0
    backtracked = False
    y, r, qprod, g = x0, 1, 1, 1
    x = ys = x0
    while g == 1:
        x = y
        for _ in range(r):
            y = (y * y + c) % N; evals += 1
        k = 0
        while k < r and g == 1:
            ys = y
            batch = min(B, r - k)
            for _ in range(batch):
                y = (y * y + c) % N; evals += 1
                qprod = qprod * abs(x - y) % N
            g = math.gcd(qprod, N); gcds += 1
            k += batch
        r *= 2
        if evals > max_evals:
            return None, evals, gcds, backtracked
    if g == N:
        backtracked = True
        g = 1
        while g == 1:
            ys = (ys * ys + c) % N; evals += 1
            g = math.gcd(abs(x - ys), N); gcds += 1
            if evals > max_evals:
                return None, evals, gcds, backtracked
    if g == N:
        return None, evals, gcds, backtracked
    return g, evals, gcds, backtracked

def run(p_bits, reps, Bs, seed0=390):
    p = prime_near(2 ** p_bits + 12345)
    q = prime_near(2 ** 30 + 987654)
    N = p * q
    rng = random.Random(seed0)
    cases = [(rng.randrange(1, N), rng.randrange(N)) for _ in range(reps)]
    res = {B: [] for B in Bs}  # (evals, gcds, backtracked, ok)
    for c, x0 in cases:
        for B in Bs:
            g, ev, gc, bt = pollard_brent(N, c, x0, B)
            ok = g is not None and N % g == 0 and 1 < g < N
            res[B].append((ev, gc, bt, ok))
    print(f"p_bits={p_bits} p={p} q={q} reps={reps} sqrtp={math.sqrt(p):.1f}", flush=True)
    base = [r[0] for r in res[Bs[0]]]
    for B in Bs:
        evs = [r[0] for r in res[B]]; gcs = [r[1] for r in res[B]]
        diffs = [e - b for e, b in zip(evs, base)]
        se = pstdev(diffs) / math.sqrt(reps) if reps > 1 else 0.0
        print(f"p_bits={p_bits} B={B} evals_mean={mean(evs):.1f} evals_med={median(evs):.1f} "
              f"evals_sd={pstdev(evs):.1f} gcds_mean={mean(gcs):.2f} "
              f"paired_diff_mean={mean(diffs):.1f}(SE{se:.1f}) "
              f"backtrack_rate={mean([r[2] for r in res[B]]):.3f} ok_rate={mean([r[3] for r in res[B]]):.3f}",
              flush=True)
    for w in (10, 100, 1000):
        costs = {B: mean([r[0] + w * r[1] for r in res[B]]) for B in Bs}
        best = min(costs, key=costs.get)
        print(f"p_bits={p_bits} w={w} best_B={best} costs=" +
              " ".join(f"B{B}:{costs[B]:.0f}" for B in Bs), flush=True)
    return res

def main():
    reps = 200 if SCALE >= 0.5 else 30
    Bs = [1, 8, 32, 128, 512, 2048, 4096]
    run(22, reps, Bs)
    run(18, reps, Bs)  # robustness

if __name__ == "__main__":
    main()
