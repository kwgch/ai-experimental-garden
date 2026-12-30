#!/usr/bin/env python3
"""exp515: contact process, mean-field critical vs spatial correlation.

Recovery rate 1 per infected; infection rate lam per SI edge.
Mean field (1D): drho/dt = -rho + 2 lam rho (1-rho), lam_c^MF = 0.5.
Known 1D critical (per-edge convention) lam_c ~ 1.6489.
Exact Gillespie with infected-list and SI-edge-list (swap-remove).
"""
import math
import random
import statistics


def ring_edges(L):
    return [(i, (i + 1) % L) for i in range(L)]


def torus2d_edges(L):
    edges = []
    for y in range(L):
        for x in range(L):
            i = y * L + x
            edges.append((i, y * L + (x + 1) % L))
            edges.append((i, ((y + 1) % L) * L + x))
    return edges


class Contact:
    def __init__(self, n, edges, init, rng):
        self.n, self.edges, self.rng = n, edges, rng
        self.state = list(init)
        self.adj = [[] for _ in range(n)]
        for eid, (u, v) in enumerate(edges):
            self.adj[u].append(eid)
            self.adj[v].append(eid)
        self.infected = [i for i in range(n) if self.state[i]]
        self.ipos = [-1] * n
        for k, i in enumerate(self.infected):
            self.ipos[i] = k
        self.si = []
        self.spos = [-1] * len(edges)
        for eid, (u, v) in enumerate(edges):
            if self.state[u] != self.state[v]:
                self.spos[eid] = len(self.si)
                self.si.append(eid)

    def _si_update(self, eid):
        u, v = self.edges[eid]
        want = self.state[u] != self.state[v]
        have = self.spos[eid] >= 0
        if want and not have:
            self.spos[eid] = len(self.si)
            self.si.append(eid)
        elif have and not want:
            k = self.spos[eid]
            last = self.si[-1]
            self.si[k] = last
            self.spos[last] = k
            self.si.pop()
            self.spos[eid] = -1

    def flip(self, x):
        self.state[x] = not self.state[x]
        if self.state[x]:
            self.ipos[x] = len(self.infected)
            self.infected.append(x)
        else:
            k = self.ipos[x]
            last = self.infected[-1]
            self.infected[k] = last
            self.ipos[last] = k
            self.infected.pop()
            self.ipos[x] = -1
        for eid in self.adj[x]:
            self._si_update(eid)

    def rho(self):
        return len(self.infected) / self.n

    def cond_neighbour(self):
        """P(neighbour infected | node infected), over directed edges from infected."""
        if not self.infected:
            return float("nan")
        tot = hit = 0
        for eid, (u, v) in enumerate(self.edges):
            if self.state[u]:
                tot += 1
                hit += self.state[v]
            if self.state[v]:
                tot += 1
                hit += self.state[u]
        return hit / tot if tot else float("nan")

    def run(self, lam, times):
        """Return rho at each time in sorted `times` (state kept at last)."""
        rng = self.rng
        out = []
        t = 0.0
        for target in times:
            while t < target and self.infected:
                rate = len(self.infected) + lam * len(self.si)
                dt = rng.expovariate(rate)
                if t + dt > target:
                    t = target
                    break
                t += dt
                if rng.random() * rate < len(self.infected):
                    x = self.infected[rng.randrange(len(self.infected))]
                    self.flip(x)
                else:
                    eid = self.si[rng.randrange(len(self.si))]
                    u, v = self.edges[eid]
                    self.flip(u if not self.state[u] else v)
            out.append(self.rho())
        return out


def trial(n, edges, lam, times, init, rng):
    c = Contact(n, edges, init, rng)
    rhos = c.run(lam, times)
    return rhos, c.cond_neighbour()


def summarise(name, rows, times):
    for j, t in enumerate(times):
        vals = [r[j] for r in rows]
        m = statistics.mean(vals)
        se = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        print(f"{name} t={t}: rho={m:.4f} SE={se:.4f} median={statistics.median(vals):.4f} "
              f"survival={sum(v > 0 for v in vals)}/{len(vals)}", flush=True)
    return statistics.mean(r[-1] for r in rows)


def main():
    rng = random.Random(515)
    times = [10, 30, 60]
    L = 1000
    edges = ring_edges(L)
    for lam in (0.6, 1.0, 1.65, 2.5):
        rows, conds = [], []
        for _ in range(24):
            rhos, cond = trial(L, edges, lam, times, [True] * L, rng)
            rows.append(rhos)
            conds.append(cond)
        mf = max(0.0, 1 - 1 / (2 * lam))
        print(f"--- 1D lam={lam} MF_rho*={mf:.3f}", flush=True)
        summarise(f"1D lam={lam}", rows, times)
        finite = [c for c in conds if c == c]
        if finite:
            print(f"1D lam={lam} cond_neighbour_infected={statistics.mean(finite):.4f} "
                  f"(n={len(finite)})", flush=True)
    L2 = 48
    edges2 = torus2d_edges(L2)
    rows, conds = [], []
    for _ in range(12):
        rhos, cond = trial(L2 * L2, edges2, 0.6, times, [True] * (L2 * L2), rng)
        rows.append(rhos)
        conds.append(cond)
    print("--- 2D lam=0.6/edge MF_rho*=0.583", flush=True)
    summarise("2D lam=0.6", rows, times)
    print(f"2D lam=0.6 cond_neighbour_infected={statistics.mean(conds):.4f}", flush=True)


if __name__ == "__main__":
    main()
