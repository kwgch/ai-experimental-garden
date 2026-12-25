"""Exp092: 2D Ising critical point vs mean field.

Wolff cluster updates, periodic boundaries. Measures Binder cumulant
U4 = 1 - <m^4>/(3<m^2>^2), <|m|>, chi = N<m^2>, energy/spin at
Tc = 2/ln(1+sqrt(2)) for L=16/32, plus chi at T=3.0 (non-critical).
Batch standard errors from blocks of consecutive measurements.
"""
import math
import random
import sys

TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


def neighbors(L):
    nb = []
    for y in range(L):
        for x in range(L):
            nb.append((y * L + (x + 1) % L, y * L + (x - 1) % L,
                       ((y + 1) % L) * L + x, ((y - 1) % L) * L + x))
    return nb


def energy_per_spin(spins, L):
    """-sum over right/down bonds / N (each bond once)."""
    total = 0
    for y in range(L):
        for x in range(L):
            i = y * L + x
            total += spins[i] * spins[y * L + (x + 1) % L]
            total += spins[i] * spins[((y + 1) % L) * L + x]
    return -total / (L * L)


def wolff_run(L, T, steps, seed, burn=2000, energy_every=10):
    rng = random.Random(seed)
    N = L * L
    spins = [1 if rng.random() < 0.5 else -1 for _ in range(N)]
    nb = neighbors(L)
    p_add = 1.0 - math.exp(-2.0 / T)
    total = sum(spins)
    ms, energies = [], []
    for step in range(burn + steps):
        seed_i = rng.randrange(N)
        s = spins[seed_i]
        cluster = [seed_i]
        in_cluster = bytearray(N)
        in_cluster[seed_i] = 1
        stack = [seed_i]
        while stack:
            i = stack.pop()
            for j in nb[i]:
                if not in_cluster[j] and spins[j] == s \
                        and rng.random() < p_add:
                    in_cluster[j] = 1
                    cluster.append(j)
                    stack.append(j)
        for i in cluster:
            spins[i] = -s
        total -= 2 * s * len(cluster)
        if step >= burn:
            ms.append(total / N)
            if (step - burn) % energy_every == 0:
                energies.append(energy_per_spin(spins, L))
    return summarize(ms, energies, N)


def _batch_se(values, blocks=20):
    n = len(values)
    size = n // blocks
    if size == 0:
        return float("nan")
    means = [sum(values[b * size:(b + 1) * size]) / size
             for b in range(blocks)]
    mu = sum(means) / blocks
    var = sum((x - mu) ** 2 for x in means) / (blocks - 1)
    return math.sqrt(var / blocks)


def summarize(ms, energies, N):
    n = len(ms)
    abs_m = sum(abs(m) for m in ms) / n
    m2 = sum(m * m for m in ms) / n
    m4 = sum(m ** 4 for m in ms) / n
    # Batch SE for U4 via block-wise U4 values.
    blocks, size = 20, n // 20
    us = []
    for b in range(blocks):
        blk = ms[b * size:(b + 1) * size]
        b2 = sum(m * m for m in blk) / size
        b4 = sum(m ** 4 for m in blk) / size
        us.append(1.0 - b4 / (3.0 * b2 * b2))
    u_mu = sum(us) / blocks
    u_se = math.sqrt(sum((u - u_mu) ** 2 for u in us) / (blocks - 1) / blocks)
    return {
        "abs_m": abs_m, "abs_m_se": _batch_se([abs(m) for m in ms]),
        "m2": m2, "chi": N * m2,
        "chi_se": N * _batch_se([m * m for m in ms]),
        "U4": 1.0 - m4 / (3.0 * m2 * m2), "U4_se": u_se,
        "energy": sum(energies) / len(energies),
        "energy_se": _batch_se(energies),
        "n_meas": n,
    }


def main():
    quick = "--quick" in sys.argv
    plan = [(16, TC, 4000 if quick else 60000, 20261225),
            (32, TC, 2000 if quick else 30000, 20261226),
            (16, TC, 2000 if quick else 30000, 777),
            (32, TC, 1000 if quick else 15000, 778),
            (16, 3.0, 2000 if quick else 30000, 20261227),
            (32, 3.0, 2000 if quick else 30000, 20261228)]
    results = {}
    for L, T, steps, seed in plan:
        r = wolff_run(L, T, steps, seed)
        results[(L, round(T, 3), seed)] = r
        print(f"L={L} T={T:.6f} seed={seed} steps={steps} "
              f"U4={r['U4']:.4f}(se{r['U4_se']:.4f}) "
              f"abs_m={r['abs_m']:.4f}(se{r['abs_m_se']:.4f}) "
              f"chi={r['chi']:.2f}(se{r['chi_se']:.2f}) "
              f"E={r['energy']:.4f}(se{r['energy_se']:.4f})")
    a = results[(16, round(TC, 3), 20261225)]
    b = results[(32, round(TC, 3), 20261226)]
    print(f"ratio abs_m 32/16 Tc = {b['abs_m'] / a['abs_m']:.4f} "
          f"(2^-1/8={2 ** -0.125:.4f})")
    print(f"ratio chi 32/16 Tc = {b['chi'] / a['chi']:.4f} "
          f"(2^7/4={2 ** 1.75:.4f})")
    print(f"|U32-U16| Tc = {abs(b['U4'] - a['U4']):.4f}")
    c = results[(16, 3.0, 20261227)]
    d = results[(32, 3.0, 20261228)]
    print(f"ratio chi 32/16 T=3 = {d['chi'] / c['chi']:.4f}")


if __name__ == "__main__":
    main()
