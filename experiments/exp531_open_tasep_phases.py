#!/usr/bin/env python3
"""exp531: open-boundary TASEP phase diagram (LD/HD/MC/shock line).

Random sequential update: N+1 slots (entry, N-1 bonds, exit) chosen
uniformly; N=127 so N+1=128 and a random byte masked with 127 is uniform.
One sweep = N+1 attempts = one time unit (each bond rate 1).
Current J = exits / measurement sweeps. Profile = time-averaged occupancy.
Quarter densities are window means centred at x=1/4 and 3/4 (sites 24-40
and 87-103) to cut bulk noise; centres 0.354/0.646 for alpha=beta=0.2.
"""
import random
import statistics


def run_condition(alpha, beta, n=127, burn=5000, measure=40000, seed=531,
                  sample_every=20, init="flat"):
    assert (n + 1) & n == 0, "n+1 must be a power of two for byte masking"
    rng = random.Random(seed)
    occ = bytearray(n)
    for i in range(n):
        if init == "ramp":
            rho = alpha + (1 - beta - alpha) * (i + 0.5) / n
        elif init == "high":
            rho = 1 - beta
        elif init == "low":
            rho = alpha
        else:
            rho = 0.5
        occ[i] = 1 if rng.random() < rho else 0
    mask = n  # n+1 slots, mask = n when n+1 is a power of two
    exits = 0
    profile = [0] * n
    samples = 0
    quarter_blocks = []  # per-block window means for SE
    block_q, block_t, block_n = 0.0, 0.0, 0
    blocks_target = 10
    sweeps_per_block = max(1, measure // blocks_target)

    def sweep_block(sweeps, measuring):
        nonlocal exits, samples, block_q, block_t, block_n
        data = rng.randbytes(sweeps * (n + 1))
        rnd = rng.random
        for b in data:
            i = b & mask
            if i == 0:
                if not occ[0] and rnd() < alpha:
                    occ[0] = 1
            elif i == n:
                if occ[n - 1] and rnd() < beta:
                    occ[n - 1] = 0
                    if measuring:
                        exits += 1
            elif occ[i - 1] and not occ[i]:
                occ[i - 1] = 0
                occ[i] = 1

    # burn-in in chunks
    done = 0
    while done < burn:
        step = min(1000, burn - done)
        sweep_block(step, False)
        done += step
    # measurement, sampling profile every sample_every sweeps
    done = 0
    while done < measure:
        step = min(sample_every, measure - done)
        sweep_block(step, True)
        done += step
        samples += 1
        for i in range(n):
            profile[i] += occ[i]
        block_q += sum(occ[24:41]) / 17
        block_t += sum(occ[87:104]) / 17
        block_n += 1
        if done % sweeps_per_block < sample_every and block_n:
            quarter_blocks.append((block_q / block_n, block_t / block_n))
            block_q = block_t = 0.0
            block_n = 0
    prof = [p / samples for p in profile]
    def window(a, b):
        return sum(prof[a:b]) / (b - a)
    def block_se(idx):
        vals = [q[idx] for q in quarter_blocks]
        if len(vals) < 2:
            return float("nan")
        return statistics.stdev(vals) / len(vals) ** 0.5
    return {
        "J": exits / measure,
        "bulk": window(54, 74),
        "quarter": window(24, 41),
        "quarter_se": block_se(0),
        "threequarter": window(87, 104),
        "threequarter_se": block_se(1),
        "rho1": prof[0],
        "rhoN": prof[n - 1],
        "samples": samples,
    }


def main():
    conds = [
        ("LD a=0.2 b=0.8", 0.2, 0.8, dict(burn=5000, measure=40000, seed=5311, init="low")),
        ("HD a=0.8 b=0.2", 0.8, 0.2, dict(burn=5000, measure=40000, seed=5312, init="high")),
        ("MC a=0.8 b=0.8", 0.8, 0.8, dict(burn=5000, measure=40000, seed=5313, init="flat")),
        ("shock a=b=0.2", 0.2, 0.2, dict(burn=30000, measure=160000, seed=5314, sample_every=100, init="ramp")),
        ("shock a=b=0.3", 0.3, 0.3, dict(burn=20000, measure=120000, seed=5315, sample_every=100, init="ramp")),
    ]
    for name, a, b, kw in conds:
        r = run_condition(a, b, **kw)
        print(f"{name}: J={r['J']:.4f} bulk={r['bulk']:.4f} "
              f"quarter={r['quarter']:.4f}(SE{r['quarter_se']:.4f}) "
              f"threequarter={r['threequarter']:.4f}(SE{r['threequarter_se']:.4f}) "
              f"diff={r['threequarter']-r['quarter']:.4f} "
              f"rho1={r['rho1']:.4f} rhoN={r['rhoN']:.4f} samples={r['samples']}", flush=True)


if __name__ == "__main__":
    main()
