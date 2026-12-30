#!/usr/bin/env python3
"""Follow-up to exp537: how fast does the ZRP condensate form?

Stationary state (exp537, exact) has one site holding ~(rho-rho_c)L
particles. Starting from uniform occupation, dynamics must coarsen:
several large sites compete and evaporate slowly because u(k)=1+b/k
barely exceeds 1 for large k. Measure, for L=50/100/200 (rho=2, b=4),
the event count to first reach max >= 0.65*N, the state at a scaled
budget of 20*L^2 events, and the final state at cap 75*L^2 events.
Source site chosen with probability prop u(n_i) via a Fenwick tree;
destination uniform among other sites. One event = one particle hop.
"""
import math
import random
import statistics


def u(k, b=4.0):
    return 0.0 if k == 0 else 1.0 + b / k


class Fenwick:
    def __init__(self, weights):
        self.n = len(weights)
        self.bit = [0.0] * (self.n + 1)
        for i, w in enumerate(weights, 1):
            self.bit[i] += w
            j = i + (i & -i)
            if j <= self.n:
                self.bit[j] += self.bit[i]
        self.total = sum(weights)

    def add(self, i, delta):
        self.total += delta
        i += 1
        while i <= self.n:
            self.bit[i] += delta
            i += i & -i

    def pick(self, x):
        idx = 0
        step = 1 << (self.n.bit_length())
        while step:
            nxt = idx + step
            if nxt <= self.n and self.bit[nxt] <= x:
                x -= self.bit[nxt]
                idx = nxt
            step //= 2
        return min(idx, self.n - 1)


def simulate(L, rho, b, cap, seed, checkpoints=()):
    rng = random.Random(seed)
    n = [rho] * L
    N = rho * L
    fw = Fenwick([u(k, b) for k in n])
    threshold = 0.65 * N
    hit = None
    snaps = {}
    cps = sorted(checkpoints)
    for e in range(1, cap + 1):
        src = fw.pick(rng.random() * fw.total)
        dst = rng.randrange(L - 1)
        if dst >= src:
            dst += 1
        old = u(n[src], b); n[src] -= 1; fw.add(src, u(n[src], b) - old)
        old = u(n[dst], b); n[dst] += 1; fw.add(dst, u(n[dst], b) - old)
        if hit is None and (n[src] >= threshold or n[dst] >= threshold):
            hit = e
        while cps and e >= cps[0]:
            s = sorted(n, reverse=True)
            snaps[cps.pop(0)] = (s[0] / N, s[1] / N,
                                 sum(1 for k in n if k > 0.1 * N))
    s = sorted(n, reverse=True)
    return {"hit": hit, "final_maxfrac": s[0] / N,
            "final_second_frac": s[1] / N, "snaps": snaps, "occ": n}


def run_L(L, reps, seed0):
    cap = 75 * L * L
    budget = 20 * L * L
    hits, finals, seconds, snap_single, snap_big = [], [], [], [], []
    for r in range(reps):
        res = simulate(L, 2, 4.0, cap, seed0 + r, checkpoints=[budget])
        if res["hit"] is not None:
            hits.append(res["hit"])
        finals.append(res["final_maxfrac"])
        seconds.append(res["final_second_frac"])
        mf, sf, nbig = res["snaps"][budget]
        snap_single.append(1.0 if sf <= 0.1 else 0.0)
        snap_big.append(nbig)
        print(f"  L={L} rep={r} hit={res['hit']} final_maxfrac="
              f"{res['final_maxfrac']:.3f} second_frac="
              f"{res['final_second_frac']:.3f} budget_maxfrac={mf:.3f} "
              f"budget_second={sf:.3f} budget_nbig={nbig}", flush=True)
    med_hit = statistics.median(hits) if hits else float("nan")
    print(f"COND L={L} reps={reps} cap={cap} budget={budget} "
          f"hit_frac={len(hits)/reps:.3f} median_hit={med_hit:.0f} "
          f"median_hit_over_L2={med_hit/L**2:.2f} "
          f"final_maxfrac_mean={statistics.mean(finals):.4f} "
          f"final_maxfrac_sd={statistics.pstdev(finals):.4f} "
          f"final_second_mean={statistics.mean(seconds):.4f} "
          f"budget_single_frac={statistics.mean(snap_single):.3f} "
          f"budget_nbig_mean={statistics.mean(snap_big):.2f}", flush=True)
    return med_hit


def main():
    med = {}
    for L, reps in [(50, 12), (100, 10), (200, 8)]:
        med[L] = run_L(L, reps, seed0=53800 + L)
    print(f"RATIO median_hit L200/L50 = {med[200]/med[50]:.2f} "
          f"L100/L50 = {med[100]/med[50]:.2f}")


if __name__ == "__main__":
    main()
