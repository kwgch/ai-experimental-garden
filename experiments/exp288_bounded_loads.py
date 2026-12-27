#!/usr/bin/env python3
"""Experiment 288: bounded loads vs key splitting under Zipf popularity.

n=100 servers, v=100 vnodes each on a ring, K=100000 keys with popularity
p_i ~ i^-alpha. Baseline: key -> clockwise successor server.
Bounded loads: keys in descending popularity, first server clockwise whose
current load < 1.25 * mean (the heavy key itself may exceed the cap).
Key splitting s: each key becomes s shards of weight p_i/s hashed
independently (segment-probability assignment).
Theory: CV^2 ~ n * sum p_i^2 + 1/v; max/mean >= n * p_1 (indivisible key).
Scale via env EXP288_SCALE for smoke runs (trials and K).
"""
import bisect
import math
import os
import random
import statistics

N = 100
V = 100
K = 100000


def zipf_weights(k, alpha):
    w = [1.0 / (i + 1) ** alpha for i in range(k)]
    s = sum(w)
    return [x / s for x in w]


def make_ring(rng, n=N, v=V):
    pts = sorted((rng.random(), srv) for srv in range(n) for _ in range(v))
    pos = [p for p, _ in pts]
    srv = [s for _, s in pts]
    # segment share per server (arc preceding each vnode belongs to it)
    share = [0.0] * n
    m = len(pts)
    for i in range(m):
        share[srv[i]] += (pos[i] - pos[i - 1]) % 1.0
    return pos, srv, share


def successor(pos, srv, x):
    i = bisect.bisect_left(pos, x)
    return srv[i % len(pos)], i % len(pos)


def stats(loads):
    mean = statistics.fmean(loads)
    cv = statistics.pstdev(loads) / mean
    return cv, max(loads) / mean, statistics.median(loads) / mean


def baseline_and_bounded(rng, weights, cap_factor=1.25):
    pos, srv, share = make_ring(rng)
    k = len(weights)
    key_pos = [rng.random() for _ in range(k)]
    base_assign = [0] * k
    base_loads = [0.0] * N
    succ_idx = [0] * k
    for i in range(k):
        s, idx = successor(pos, srv, key_pos[i])
        base_assign[i] = s
        succ_idx[i] = idx
        base_loads[s] += weights[i]
    mean = 1.0 / N
    cap = cap_factor * mean
    loads = [0.0] * N
    moved_keys = 0
    moved_weight = 0.0
    m = len(pos)
    for i in range(k):  # weights already descending
        idx = succ_idx[i]
        seen = set()
        chosen = base_assign[i]
        for step in range(m):
            s = srv[(idx + step) % m]
            if s in seen:
                continue
            seen.add(s)
            if loads[s] < cap:
                chosen = s
                break
            if len(seen) == N:
                chosen = min(range(N), key=lambda j: loads[j])
                break
        loads[chosen] += weights[i]
        if chosen != base_assign[i]:
            moved_keys += 1
            moved_weight += weights[i]
    return base_loads, loads, moved_keys / k, moved_weight


def split_loads(rng, weights, share, s):
    cum = []
    acc = 0.0
    for q in share:
        acc += q
        cum.append(acc)
    loads = [0.0] * N
    for p in weights:
        w = p / s
        for _ in range(s):
            j = bisect.bisect_left(cum, rng.random())
            loads[min(j, N - 1)] += w
    return loads


def main():
    scale = float(os.environ.get("EXP288_SCALE", "1.0"))
    trials = max(2, int(20 * scale))
    k = max(2000, int(K * scale)) if scale < 1 else K
    print(f"exp288 bounded loads trials={trials} K={k} n={N} v={V} seed=20261228")
    for alpha in (1.0, 1.5):
        weights = zipf_weights(k, alpha)
        herf = sum(p * p for p in weights)
        print(f"-- alpha={alpha} sum_p2={herf:.6f} n*sum_p2={N*herf:.4f} "
              f"predCV={math.sqrt(N*herf + 1.0/V):.4f} p1={weights[0]:.4f} n*p1={N*weights[0]:.3f}")
        rng = random.Random(20261228 + int(alpha * 10))
        rows = {"base": [], "bounded": [], "split10": [], "split100": []}
        moved = []
        t_alpha = trials if alpha == 1.0 else max(2, trials // 2)
        for t in range(t_alpha):
            base, bounded, mk, mw = baseline_and_bounded(rng, weights)
            rows["base"].append(stats(base))
            rows["bounded"].append(stats(bounded))
            moved.append((mk, mw))
            if alpha == 1.0:
                _, _, share = make_ring(random.Random(9000 + t))
                if t < max(2, trials // 2):
                    rows["split10"].append(stats(split_loads(rng, weights, share, 10)))
                if t < 3:
                    rows["split100"].append(stats(split_loads(rng, weights, share, 100)))
        for name, rs in rows.items():
            if not rs:
                continue
            cvs = [r[0] for r in rs]
            maxs = [r[1] for r in rs]
            meds = [r[2] for r in rs]
            print(f"  {name}: CV={statistics.fmean(cvs):.4f} (sd {statistics.pstdev(cvs):.4f}) "
                  f"max/mean={statistics.fmean(maxs):.3f} (sd {statistics.pstdev(maxs):.3f}) "
                  f"median/mean={statistics.fmean(meds):.3f} trials={len(rs)}")
        print(f"  moved: keys={statistics.fmean(m[0] for m in moved):.4f} "
              f"weight={statistics.fmean(m[1] for m in moved):.4f}")


if __name__ == "__main__":
    main()
