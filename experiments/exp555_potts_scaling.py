"""exp555: 2D Potts q=2,3,4 critical scaling vs Landau first-order alternative.

Wolff cluster sampling at beta_c = ln(1+sqrt(q)).
m_vec^2 = (q/(q-1)) * sum_a (f_a - 1/q)^2   (reduces to m^2 for q=2)
chi = N <m_vec^2>,  C = beta^2 N Var(e),  e = E/N, E = -#satisfied bonds.
"""
import math
import random
import statistics
import sys
import time


def wolff_run(q, L, beta, n_clusters, seed, init='random', burn_flips=None):
    rng = random.Random(seed)
    N = L * L
    state = [0]*N if init=='ordered' else [rng.randrange(q) for _ in range(N)]
    counts = [0] * q
    for s in state:
        counts[s] += 1
    nbrs = []
    for y in range(L):
        for x in range(L):
            i = y * L + x
            nbrs.append((y * L + (x + 1) % L, y * L + (x - 1) % L,
                         ((y + 1) % L) * L + x, ((y - 1) % L) * L + x))
    # satisfied bonds (right+down only, each bond once)
    sat = 0
    for y in range(L):
        for x in range(L):
            i = y * L + x
            if state[i] == state[y * L + (x + 1) % L]:
                sat += 1
            if state[i] == state[((y + 1) % L) * L + x]:
                sat += 1
    p_add = 1.0 - math.exp(-beta)
    rand = rng.random
    in_cl = bytearray(N)
    if burn_flips is None:
        burn_flips = 1500 * N
    ms, es, csizes = [], [], []
    flipped = 0
    step = 0
    while len(ms) < n_clusters:
        seed_i = rng.randrange(N)
        a = state[seed_i]
        b = rng.randrange(q - 1)
        if b >= a:
            b += 1
        cluster = [seed_i]
        in_cl[seed_i] = 1
        stack = [seed_i]
        while stack:
            i = stack.pop()
            for j in nbrs[i]:
                if not in_cl[j] and state[j] == a and rand() < p_add:
                    in_cl[j] = 1
                    cluster.append(j)
                    stack.append(j)
        # energy change: boundary bonds only
        dsat = 0
        for i in cluster:
            for j in nbrs[i]:
                if not in_cl[j]:
                    if state[j] == a:
                        dsat -= 1
                    elif state[j] == b:
                        dsat += 1
        sat += dsat
        for i in cluster:
            state[i] = b
            in_cl[i] = 0
        counts[a] -= len(cluster)
        counts[b] += len(cluster)
        flipped += len(cluster)
        step += 1
        if flipped >= burn_flips:
            msq = (q / (q - 1.0)) * sum((c / N - 1.0 / q) ** 2 for c in counts)
            ms.append(math.sqrt(msq))
            es.append(-sat / N)
            csizes.append(len(cluster))
    return ms, es, csizes


def block_se(xs, nblocks=40):
    n = len(xs)
    bs = n // nblocks
    if bs == 0:
        return float("nan")
    means = [statistics.fmean(xs[i * bs:(i + 1) * bs]) for i in range(nblocks)]
    return statistics.stdev(means) / math.sqrt(nblocks)


def summarize(q, L, beta, n_clusters, seed, init='random'):
    t0 = time.time()
    ms, es, cs = wolff_run(q, L, beta, n_clusters, seed, init=init)
    N = L * L
    m_mean = statistics.fmean(ms)
    m_med = statistics.median(ms)
    chi = N * statistics.fmean([m * m for m in ms])
    e_mean = statistics.fmean(es)
    c_heat = beta * beta * N * statistics.pvariance(es)
    # block SEs for m and e; chi/C SE via block estimates
    chi_se = N * block_se([m * m for m in ms])
    nb = 40
    bs = len(es) // nb
    c_blocks = [beta * beta * N * statistics.pvariance(es[i * bs:(i + 1) * bs])
                for i in range(nb)]
    c_se = statistics.stdev(c_blocks) / math.sqrt(nb)
    out = dict(q=q, L=L, beta=beta, m=m_mean, m_se=block_se(ms), m_med=m_med,
               chi=chi, chi_se=chi_se, e=e_mean, e_se=block_se(es),
               C=c_heat, C_se=c_se, csize=statistics.fmean(cs),
               n=len(ms), sec=time.time() - t0)
    print(f"q={q} L={L} beta={beta:.5f} m={m_mean:.4f}({out['m_se']:.4f}) "
          f"med={m_med:.4f} mean/med={m_mean/m_med:.3f} chi={chi:.2f}({chi_se:.2f}) "
          f"e={e_mean:.4f}({out['e_se']:.4f}) C={c_heat:.3f}({c_se:.3f}) "
          f"<cl>={out['csize']:.1f} n={len(ms)} {out['sec']:.1f}s", flush=True)
    return out


def ratio(a, b, key, se_key):
    r = a[key] / b[key]
    se = r * math.hypot(a[se_key] / a[key], b[se_key] / b[key])
    return r, se


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    plan = {16: 20000, 24: 15000, 32: 10000, 48: 6000}
    res = {}
    seed = 555000
    for q, Ls in [(2, [16, 48]), (3, [16, 24, 32, 48]), (4, [16, 32, 48])]:
        beta_c = math.log(1 + math.sqrt(q))
        for L in Ls:
            seed += 1
            res[(q, L)] = summarize(q, L, beta_c,
                                    int(plan[L] * scale), seed)
    print("\n-- ratios L48/L16 (Landau 1st-order alt: m=1, chi=C=27) --")
    for q in (2, 3, 4):
        for key, se_key, center in [("m", "m_se", None), ("chi", "chi_se", None),
                                    ("C", "C_se", None)]:
            r, se = ratio(res[(q, 48)], res[(q, 16)], key, se_key)
            print(f"q={q} {key} ratio48/16 = {r:.3f} +- {se:.3f}")
    print("\n-- q=3 L dependence --")
    for L in (16, 24, 32, 48):
        r = res[(3, L)]
        print(f"L={L} m={r['m']:.4f} chi={r['chi']:.2f} C={r['C']:.3f} e={r['e']:.4f}")
    # log-log slopes q=3
    for key in ("m", "chi", "C"):
        xs = [math.log(L) for L in (16, 24, 32, 48)]
        ys = [math.log(res[(3, L)][key]) for L in (16, 24, 32, 48)]
        xm, ym = statistics.fmean(xs), statistics.fmean(ys)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / \
            sum((x - xm) ** 2 for x in xs)
        print(f"q=3 slope dln{key}/dlnL = {slope:.3f}")
    print("\n-- equilibration diagnostic q=3 L=48 ordered init --")
    seed += 1
    summarize(3, 48, math.log(1 + math.sqrt(3)), int(plan[48] * scale), seed, init='ordered')
    print("\n-- robustness q=3 L=32 off-critical --")
    beta_c = math.log(1 + math.sqrt(3))
    for fac in (0.95, 1.05):
        seed += 1
        r = summarize(3, 32, beta_c * fac, int(10000 * scale), seed)
        print(f"beta factor {fac}: m ratio vs Tc = {r['m']/res[(3,32)]['m']:.3f}")


if __name__ == "__main__":
    main()
