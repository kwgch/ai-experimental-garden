"""exp286 follow-up (Uncertainty285): lambda2 value, start-vector and
teleport-distribution dependence, non-normal directed shift chain."""
import math
import random
import statistics
import sys


def random_regular(n, deg, rng):
    """Union of deg random perfect matchings, rejecting a matching that
    creates a multi-edge. Stub pairing at deg=6 has simple-graph success
    ~exp(-(deg^2-1)/4) ~ 1.6e-4 and is far too slow."""
    assert n % 2 == 0
    adj = [set() for _ in range(n)]
    for _ in range(deg):
        while True:
            perm = list(range(n))
            rng.shuffle(perm)
            pairs = [(perm[i], perm[i + 1]) for i in range(0, n, 2)]
            if all(b not in adj[a] for a, b in pairs):
                break
        for a, b in pairs:
            adj[a].add(b)
            adj[b].add(a)
    return [sorted(s) for s in adj]


def apply_p(adj, deg, x):
    n = len(adj)
    return [sum(x[i] for i in adj[j]) / deg for j in range(n)]


def lambda2_estimate(adj, deg, rng, steps=80):
    """Largest Ritz value below 1 via Lanczos with full reorthogonalization
    on P restricted to mean-zero vectors. Plain power iteration mixes the
    negative spectral edge (lambda_min ~ -0.745) and underestimates."""
    n = len(adj)
    q = [rng.gauss(0, 1) for _ in range(n)]
    m = statistics.mean(q)
    q = [v - m for v in q]
    norm = math.sqrt(sum(v * v for v in q))
    q = [v / norm for v in q]
    basis = [q]
    alphas, betas = [], []
    for _ in range(steps):
        w = apply_p(adj, deg, basis[-1])
        m = statistics.mean(w)
        w = [v - m for v in w]
        alpha = sum(a * b for a, b in zip(basis[-1], w))
        alphas.append(alpha)
        w = [wi - alpha * qi for wi, qi in zip(w, basis[-1])]
        for qi in basis:  # full reorthogonalization
            c = sum(a * b for a, b in zip(qi, w))
            w = [wi - c * qij for wi, qij in zip(w, qi)]
        beta = math.sqrt(sum(v * v for v in w))
        if beta < 1e-12:
            break
        betas.append(beta)
        basis.append([v / beta for v in w])
    # Ritz values of tridiagonal T via Sturm bisection for the largest
    k = len(alphas)

    def count_above(lam):
        # number of eigenvalues of T greater than lam (Sturm sequence)
        cnt = 0
        d = alphas[0] - lam
        if d > 0:
            cnt += 1
        for i in range(1, k):
            if abs(d) < 1e-14:
                d = 1e-14
            d = (alphas[i] - lam) - betas[i - 1] ** 2 / d
            if d > 0:
                cnt += 1
        return cnt

    lo, hi = -1.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if count_above(mid) >= 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def pagerank(adj_in, outdeg, d, x0, teleport, x_star, tol=1e-10, maxiter=8000):
    """Column-stochastic PageRank; dangling nodes (outdeg 0) redistribute
    via teleport vector. Returns iterations, late L2 err ratio, max L1 ratio."""
    n = len(adj_in)
    if isinstance(outdeg, int):
        outdeg = [outdeg] * n
    x = list(x0)
    prev_err = None
    ratios = {}
    max_l1_ratio = 0.0
    prev_l1 = sum(abs(x[i] - x_star[i]) for i in range(n))
    if prev_l1 < tol:
        return {"iters": 0, "ratios": ratios, "max_l1_ratio": 0.0, "x": x}
    iters = None
    for k in range(1, maxiter + 1):
        dangling = sum(x[i] for i in range(n) if outdeg[i] == 0)
        base = (1 - d) + d * dangling
        y = [base * teleport[j] for j in range(n)]
        for j in range(n):
            s = 0.0
            for i in adj_in[j]:
                s += x[i] / outdeg[i]
            y[j] += d * s
        x = y
        err = math.sqrt(sum((x[i] - x_star[i]) ** 2 for i in range(n)))
        l1 = sum(abs(x[i] - x_star[i]) for i in range(n))
        if prev_err:
            ratios[k] = err / prev_err
        if prev_l1 > 0:
            max_l1_ratio = max(max_l1_ratio, l1 / prev_l1)
        prev_err, prev_l1 = err, l1
        if l1 < tol:
            iters = k
            break
    return {"iters": iters, "ratios": ratios,
            "max_l1_ratio": max_l1_ratio, "x": x}


def avg_ratio(ratios, lo, hi):
    v = [ratios[k] for k in range(lo, hi + 1) if k in ratios]
    return statistics.mean(v) if v else float("nan")


def shift_chain(n):
    """i -> i+1 for i<n-1; last node dangling. adj_in form."""
    adj_in = [[] for _ in range(n)]
    outdeg = [0] * n
    for i in range(n - 1):
        adj_in[i + 1].append(i)
        outdeg[i] = 1
    return adj_in, outdeg


def chain_stationary(n, d):
    """Solve chain PageRank by long iteration to machine precision."""
    adj_in, outdeg = shift_chain(n)
    uniform = [1 / n] * n
    x = list(uniform)
    for _ in range(20000):
        dangling = x[n - 1]
        base = (1 - d) + d * dangling
        y = [base / n] * n
        for j in range(1, n):
            y[j] += d * x[j - 1]
        if sum(abs(y[i] - x[i]) for i in range(n)) < 1e-15:
            x = y
            break
        x = y
    return x


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 286
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    rng = random.Random(seed)
    n = 2000
    uniform = [1 / n] * n
    e0 = [1.0] + [0.0] * (n - 1)

    reg = random_regular(n, 6, rng)
    lam = lambda2_estimate(reg, 6, rng)
    print(f"reg6 n={n} lambda2={lam:.4f} d*lambda2(0.85)={0.85 * lam:.4f} "
          f"AB={2 * math.sqrt(5) / 6:.4f}", flush=True)
    r_e0 = pagerank(reg, 6, 0.85, e0, uniform, uniform)
    print(f"reg6 d0.85 e0 iters={r_e0['iters']} "
          f"err_ratio40_80={avg_ratio(r_e0['ratios'], 40, 80):.4f} "
          f"max_l1_ratio={r_e0['max_l1_ratio']:.4f}", flush=True)
    r_uni = pagerank(reg, 6, 0.85, uniform, uniform, uniform)
    print(f"reg6 d0.85 uniform_start iters={r_uni['iters']}", flush=True)
    for trial in range(3):
        w = [rng.expovariate(1.0) for _ in range(n)]
        tot = sum(w)
        x0 = [v / tot for v in w]
        l1_0 = sum(abs(v - 1 / n) for v in x0)
        r = pagerank(reg, 6, 0.85, x0, uniform, uniform)
        print(f"reg6 d0.85 dirichlet{trial} iters={r['iters']} "
              f"init_L1={l1_0:.4f}", flush=True)
    # concentrated teleport: stationary unknown -> long-run reference
    ref = pagerank(reg, 6, 0.85, uniform, e0, uniform, tol=0, maxiter=400)
    x_star = ref["x"]
    r_conc = pagerank(reg, 6, 0.85, e0, e0, x_star)
    print(f"reg6 d0.85 teleport_e0 iters={r_conc['iters']} "
          f"err_ratio40_80={avg_ratio(r_conc['ratios'], 40, 80):.4f} "
          f"max_l1_ratio={r_conc['max_l1_ratio']:.4f} "
          f"xstar_max={max(x_star):.4f}", flush=True)
    r99 = pagerank(reg, 6, 0.99, e0, uniform, uniform)
    print(f"reg6 d0.99 e0 iters={r99['iters']} "
          f"err_ratio40_80={avg_ratio(r99['ratios'], 40, 80):.4f}", flush=True)

    # shift chain (eigenvalues all zero, non-normal)
    adj_in, outdeg = shift_chain(n)
    for d in (0.85, 0.99):
        xs = chain_stationary(n, d)
        r = pagerank(adj_in, outdeg, d, e0, uniform, xs)
        print(f"chain n={n} d={d} iters={r['iters']} "
              f"err_ratio40_80={avg_ratio(r['ratios'], 40, 80):.4f} "
              f"max_l1_ratio={r['max_l1_ratio']:.4f} "
              f"xstar_max={max(xs):.5f} xstar_min={min(xs):.5f}", flush=True)

    # robustness: lambda2 vs n
    for nn in (500, 8000):
        if scale < 1 and nn > 2000:
            nn = 2000
        reg_n = random_regular(nn, 6, rng)
        lam_n = lambda2_estimate(reg_n, 6, rng)
        print(f"reg6 n={nn} lambda2={lam_n:.4f}", flush=True)


if __name__ == "__main__":
    main()
