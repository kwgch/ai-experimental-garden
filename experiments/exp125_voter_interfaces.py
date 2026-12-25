#!/usr/bin/env python3
"""Exp125: 1D voter model interface density via annihilating walls.

Ring of N sites, each site rate 1 copies a random neighbour.  A domain
wall (edge between differing spins) jumps left/right at rate 1/2 each;
two walls on the same edge annihilate.  This wall process is exact for
the voter model.  Duality: rho(t) = 2p(1-p) * P(two coalescing walks
starting distance 1 apart have not coalesced) ~ 2p(1-p)/sqrt(pi t),
so for p=0.5, rho ~ 1/(2 sqrt(pi t)) = 0.2821/sqrt(t).

Magnetisation is reconstructed from wall gaps: spins alternate between
walls; the sign of the first domain is tracked from the initial spins
and flips only if... it never flips (walls move, domain identities
persist), so m = sum_k (-1)^k gap_k * s0 / N with gaps in ring order.
"""
import math
import random
import statistics


def walls_from_spins(spins):
    n = len(spins)
    return [i for i in range(n) if spins[i] != spins[(i + 1) % n]]


class WallSet:
    """Set of wall positions with O(1) random pick / move / annihilate."""

    def __init__(self, positions):
        self.pos = list(positions)
        self.idx = {p: i for i, p in enumerate(self.pos)}

    def __len__(self):
        return len(self.pos)

    def remove(self, p):
        i = self.idx.pop(p)
        last = self.pos.pop()
        if i < len(self.pos):
            self.pos[i] = last
            self.idx[last] = i

    def move(self, p, q):
        i = self.idx.pop(p)
        self.pos[i] = q
        self.idx[q] = i


def simulate(n, p_init, times, rng):
    """Return dict time -> (n_walls, gaps list, magnetisation)."""
    spins = [1 if rng.random() < p_init else -1 for _ in range(n)]
    s0 = spins[0]
    walls = WallSet(walls_from_spins(spins))
    out = {}
    t = 0.0
    for target in sorted(times):
        while walls and t < target:
            # each wall jumps at total rate 1
            dt = rng.expovariate(len(walls))
            if t + dt > target:
                t = target
                break
            t += dt
            w = walls.pos[rng.randrange(len(walls))]
            q = (w + (1 if rng.random() < 0.5 else -1)) % n
            if q in walls.idx:
                walls.remove(q)
                walls.remove(w)
            else:
                walls.move(w, q)
        if walls:
            ws = sorted(walls.pos)
            gaps = []
            # domain starting after wall ws[k] runs to wall ws[k+1];
            # its spin sign relative to site 0 needs care: walk domains
            # in order and assign alternating signs anchored at site 0.
            # Site 0 lies in the domain that ends at the first wall >= 0
            # i.e. the domain after the last wall.  Build (start, length)
            # for each domain: domain k starts at ws[k]+1 (mod n).
            domains = []
            for k in range(len(ws)):
                start = (ws[k] + 1) % n
                length = (ws[(k + 1) % len(ws)] - ws[k]) % n
                domains.append((start, length))
            # anchor: domain containing site 0 has sign s0; site 0 is in
            # domain k iff walking ln steps from st passes 0
            anchor = 0
            for k, (st, ln) in enumerate(domains):
                if (0 - st) % n < ln:
                    anchor = k
                    break
            total = 0
            for k, (st, ln) in enumerate(domains):
                sign = s0 if (k - anchor) % 2 == 0 else -s0
                total += sign * ln
                gaps.append(ln)
            out[target] = (len(walls), gaps, total / n)
        else:
            out[target] = (0, [n], float(s0))
    return out


def run(n, p_init, trials, seed, times):
    rng = random.Random(seed)
    agg = {t: {"walls": [], "gaps": [], "m": []} for t in times}
    for _ in range(trials):
        res = simulate(n, p_init, times, rng)
        for t in times:
            w, gaps, m = res[t]
            agg[t]["walls"].append(w)
            agg[t]["gaps"].extend(gaps)
            agg[t]["m"].append(m)
    return agg


def report(label, agg, n, trials):
    print(f"[{label}] N={n} trials={trials}")
    rho = {}
    for t in sorted(agg):
        walls = agg[t]["walls"]
        r = statistics.mean(walls) / n
        se = (statistics.stdev(walls) / math.sqrt(len(walls)) / n
              if len(walls) > 1 else 0.0)
        rho[t] = r
        gaps = sorted(agg[t]["gaps"])
        med_gap = gaps[len(gaps) // 2]
        pooled_mean_gap = n * trials / max(sum(walls), 1)
        msd = statistics.stdev(agg[t]["m"]) if trials > 1 else 0.0
        consensus = sum(1 for w in walls if w == 0) / trials
        print(f"  t={t:g} rho={r:.5f} (SE {se:.5f}) rho*sqrt(t)="
              f"{r * math.sqrt(t):.4f} walls/trial={statistics.mean(walls):.1f} "
              f"pooled_mean_gap={pooled_mean_gap:.1f} median_gap={med_gap} "
              f"med/mean={med_gap / pooled_mean_gap:.3f} "
              f"sd(m)={msd:.4f} consensus={consensus:.3f}")
    return rho


def main():
    times = [10, 30, 100, 300, 1000]
    agg = run(2000, 0.5, 300, seed=125000, times=times)
    rho = report("p=0.5", agg, 2000, 300)
    print(f"rho(1000)/rho(100) = {rho[1000] / rho[100]:.4f} "
          f"(t^-1/2: {math.sqrt(100 / 1000):.4f})")
    print(f"theory rho(t)*sqrt(t) = {1 / (2 * math.sqrt(math.pi)):.4f}")
    agg_alt = run(2000, 0.5, 150, seed=925000, times=[100, 1000])
    report("p=0.5 altseed", agg_alt, 2000, 150)
    agg_p = run(2000, 0.2, 300, seed=125200, times=[100, 300, 1000])
    rho_p = report("p=0.2 robustness", agg_p, 2000, 300)
    print(f"rho_p0.2(300)/rho_p0.5(300) = {rho_p[300] / rho[300]:.4f} "
          f"(dual factor 0.64)")


if __name__ == "__main__":
    main()
