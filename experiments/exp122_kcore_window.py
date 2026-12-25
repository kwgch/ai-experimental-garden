#!/usr/bin/env python3
"""Follow-up 122 (Uncertainty 124): finite-size window of the ER 3-core jump.

Measure P(3-core fraction > 0.1) vs mean degree c for n = 2000/8000/32000,
fit a logistic in c, and extract c50 and width w = c75 - c25 = 2 log 3 / slope.
Question: does w shrink as a power n^-alpha (alpha ~ 1/3..1/2), or barely
shrink (1/log n type, ratio ~0.73 over 16x in n)?
"""
import argparse, json, math, random
from collections import deque


def peel_fraction(n, adj, deg, k):
    alive = [True] * n
    dq = deque(i for i in range(n) if deg[i] < k)
    removed = 0
    while dq:
        u = dq.popleft()
        if not alive[u] or deg[u] >= k:
            continue
        alive[u] = False; removed += 1
        for w in adj[u]:
            if alive[w]:
                deg[w] -= 1
                if deg[w] < k:
                    dq.append(w)
    return (n - removed) / n


def core_fraction(n, edges, k):
    adj = [[] for _ in range(n)]
    deg = [0] * n
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
        deg[u] += 1; deg[v] += 1
    return peel_fraction(n, adj, deg, k)


def er_core_fraction(n, c, rng, k=3):
    m = int(round(c * n / 2))
    adj = [[] for _ in range(n)]
    deg = [0] * n
    seen = set()
    rand = rng.random
    added = 0
    while added < m:
        u = int(rand() * n); v = int(rand() * n)
        if u == v:
            continue
        if u > v:
            u, v = v, u
        code = u * n + v
        if code in seen:
            continue
        seen.add(code)
        adj[u].append(v); adj[v].append(u)
        deg[u] += 1; deg[v] += 1
        added += 1
    return peel_fraction(n, adj, deg, k)


def logistic_fit(cs, successes, trials):
    """Newton fit of logit P = a + b*(c - c0); returns c50, width, slope SE."""
    c0 = sum(cs) / len(cs)
    a, b = 0.0, 50.0
    for _ in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for c, s, t in zip(cs, successes, trials):
            x = c - c0
            z = a + b * x
            p = 1.0 / (1.0 + math.exp(-z)) if z > -60 else 0.0
            w = t * p * (1.0 - p)
            r = s - t * p
            g0 += r; g1 += r * x
            h00 += w; h01 += w * x; h11 += w * x * x
        det = h00 * h11 - h01 * h01
        if det <= 0:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a += da; b += db
        if abs(da) < 1e-12 and abs(db) < 1e-10:
            break
    # covariance = H^-1 at the fit
    h00 = h01 = h11 = 0.0
    for c, s, t in zip(cs, successes, trials):
        x = c - c0
        z = a + b * x
        p = 1.0 / (1.0 + math.exp(-z)) if z > -60 else 0.0
        w = t * p * (1.0 - p)
        h00 += w; h01 += w * x; h11 += w * x * x
    det = h00 * h11 - h01 * h01
    var_b = h00 / det if det > 0 else float("nan")
    width = 2.0 * math.log(3.0) / b
    return {"c50": c0 - a / b, "slope": b, "slope_se": math.sqrt(var_b),
            "width": width,
            "width_se": width * math.sqrt(var_b) / abs(b)}


def run_grid(n, cs, trials, seed):
    rng = random.Random(seed)
    succ, per_c = [], {}
    for c in cs:
        fracs = [er_core_fraction(n, c, rng) for _ in range(trials)]
        big = [f for f in fracs if f > 0.1]
        succ.append(len(big))
        per_c[str(c)] = {
            "p_gt_0.1": len(big) / trials,
            "cond_mean_gt_0.1": (sum(big) / len(big)) if big else None,
            "p_intermediate": sum(1 for f in fracs if 0.01 < f <= 0.1) / trials,
            "mean_frac": sum(fracs) / trials,
        }
    fit = logistic_fit(cs, succ, [trials] * len(cs))
    return {"per_c": per_c, "fit": fit, "trials_per_c": trials}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(run_grid(2000, [3.3, 3.35, 3.4], 5, 1))); return
    res = {}
    res["n2000"] = run_grid(2000, [3.20 + 0.05 * i for i in range(7)], 200, 12201)
    res["n8000"] = run_grid(8000, [3.275 + 0.025 * i for i in range(7)], 100, 12202)
    res["n32000"] = run_grid(32000, [3.30 + 0.0125 * i for i in range(9)], 50, 12203)
    w = {n: res[f"n{n}"]["fit"]["width"] for n in (2000, 8000, 32000)}
    res["width_ratios"] = {
        "w8000_w2000": w[8000] / w[2000],
        "w32000_w2000": w[32000] / w[2000],
        "w32000_w8000": w[32000] / w[8000],
        "alpha_2000_32000": -math.log(w[32000] / w[2000]) / math.log(16.0),
        "alpha_2000_8000": -math.log(w[8000] / w[2000]) / math.log(4.0),
        "alpha_8000_32000": -math.log(w[32000] / w[8000]) / math.log(4.0),
    }
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
