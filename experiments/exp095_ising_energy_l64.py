"""Exp095 (Uncertainty96): Ising Tc energy finite-L correction at L=64.

Primary: exact Ferdinand-Fisher finite-size partition function on the
L x L torus, E(L) = -(1/L^2) d logZ/dK at Kc, numeric derivative.
Validated against brute-force enumeration at L=4 (tests).
Sign of the fourth term flips below Kc (checked against brute force).

Secondary: Wolff cluster MC for U4 / chi / abs_m ratios at L=32/64.
Wolff energy itself is NOT used as primary: smoke runs showed the
energy is a slow mode under Wolff flips (half-run means differed by
0.01 at L=32), so MC energy is reported only for comparison.
"""
import cmath
import math
import random
import sys

KC = 0.5 * math.log(1.0 + math.sqrt(2.0))
TC = 1.0 / KC
E_INF = -math.sqrt(2.0)


def _terms(L, K):
    out = []
    for parity in (1, 0):
        for fn in (cmath.cosh, cmath.sinh):
            s = 0j
            zero = False
            for r in range(parity, 2 * L, 2):
                c = math.cosh(2 * K) / math.tanh(2 * K) \
                    - math.cos(math.pi * r / L)
                v = 2 * fn(L * cmath.acosh(c) / 2)
                if abs(v) < 1e-14:
                    zero = True
                    break
                s += cmath.log(v)
            out.append(None if zero else s)
    return out


def log_z(L, K):
    signs = (1, 1, 1, 1) if K >= KC else (1, 1, 1, -1)
    ts = _terms(L, K)
    m = max(t.real for t in ts if t is not None)
    tot = sum(sg * cmath.exp(t - m) if t is not None else 0j
              for sg, t in zip(signs, ts))
    val = -math.log(2) + (L * L / 2) * math.log(2 * math.sinh(2 * K)) \
        + m + cmath.log(tot)
    return val.real


def energy_exact(L, h=1e-6):
    return -(log_z(L, KC + h) - log_z(L, KC - h)) / (2 * h) / (L * L)


def neighbors(L):
    nb = []
    for y in range(L):
        for x in range(L):
            nb.append((y * L + (x + 1) % L, y * L + (x - 1) % L,
                       ((y + 1) % L) * L + x, ((y - 1) % L) * L + x))
    return nb


def energy_per_spin(spins, L):
    total = 0
    for y in range(L):
        for x in range(L):
            i = y * L + x
            total += spins[i] * spins[y * L + (x + 1) % L]
            total += spins[i] * spins[((y + 1) % L) * L + x]
    return -total / (L * L)


def _batch_se(values, blocks=20):
    n = len(values)
    size = n // blocks
    means = [sum(values[b * size:(b + 1) * size]) / size
             for b in range(blocks)]
    mu = sum(means) / blocks
    var = sum((x - mu) ** 2 for x in means) / (blocks - 1)
    return math.sqrt(var / blocks)


def wolff_run(L, steps, seed, burn=3000, energy_every=10):
    rng = random.Random(seed)
    N = L * L
    spins = [1 if rng.random() < 0.5 else -1 for _ in range(N)]
    nb = neighbors(L)
    p_add = 1.0 - math.exp(-2.0 / TC)
    total = sum(spins)
    ms, energies = [], []
    seen = [0] * N
    stamp = 0
    rand = rng.random
    for step in range(burn + steps):
        seed_i = rng.randrange(N)
        s = spins[seed_i]
        stamp += 1
        cluster = [seed_i]
        seen[seed_i] = stamp
        stack = [seed_i]
        while stack:
            i = stack.pop()
            for j in nb[i]:
                if seen[j] != stamp and spins[j] == s and rand() < p_add:
                    seen[j] = stamp
                    cluster.append(j)
                    stack.append(j)
        for i in cluster:
            spins[i] = -s
        total -= 2 * s * len(cluster)
        if step >= burn:
            ms.append(total / N)
            if (step - burn) % energy_every == 0:
                energies.append(energy_per_spin(spins, L))
    n = len(ms)
    m2 = sum(m * m for m in ms) / n
    m4 = sum(m ** 4 for m in ms) / n
    return {"abs_m": sum(abs(m) for m in ms) / n, "chi": N * m2,
            "U4": 1.0 - m4 / (3.0 * m2 * m2),
            "energy": sum(energies) / len(energies),
            "energy_se": _batch_se(energies),
            "abs_m_se": _batch_se([abs(m) for m in ms]),
            "chi_se": N * _batch_se([m * m for m in ms])}


def main():
    quick = "--quick" in sys.argv
    exact = {}
    for L in (8, 16, 32, 64, 128):
        e = energy_exact(L)
        exact[L] = e
        print(f"exact L={L} E={e:.8f} corr={e-E_INF:.8f} "
              f"corr*L={(e-E_INF)*L:.6f}")
    c = {L: exact[L] - E_INF for L in exact}
    print(f"exact corr ratio 32/16={c[32]/c[16]:.6f} "
          f"64/32={c[64]/c[32]:.6f} 128/64={c[128]/c[64]:.6f} "
          f"(1/L:0.5, logL/L:0.625/0.600/0.583)")
    plan = [(32, 3000 if quick else 30000, 20261226),
            (64, 1500 if quick else 20000, 20261227)]
    res = {}
    for L, steps, seed in plan:
        r = wolff_run(L, steps, seed)
        res[L] = r
        print(f"MC L={L} steps={steps} E={r['energy']:.5f}"
              f"(se{r['energy_se']:.5f}) U4={r['U4']:.4f} "
              f"abs_m={r['abs_m']:.4f}(se{r['abs_m_se']:.4f}) "
              f"chi={r['chi']:.2f}(se{r['chi_se']:.2f})", flush=True)
    print(f"chi ratio 64/32={res[64]['chi']/res[32]['chi']:.4f} "
          f"(2^7/4={2**1.75:.4f})")
    print(f"abs_m ratio 64/32={res[64]['abs_m']/res[32]['abs_m']:.4f} "
          f"(2^-1/8={2**-0.125:.4f})")


if __name__ == "__main__":
    main()
