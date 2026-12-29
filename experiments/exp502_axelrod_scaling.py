#!/usr/bin/env python3
"""exp502 (follow-up of exp501 transfer C x J): Axelrod finite-size scaling,
initial active-bond spanning as predictor, boundary region sizes."""
import math
import random
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp501_transfer_cj_axelrod import grid_edges, regions, run_axelrod, similarity


def initial_spanning(culture, L, F):
    """Does the initial active-bond graph (share >= 1 trait) span the grid?"""
    n = L * L
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in grid_edges(L):
        if similarity(culture[u], culture[v]) >= 1:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    left = {find(y * L) for y in range(L)}
    right = {find(y * L + L - 1) for y in range(L)}
    top = {find(x) for x in range(L)}
    bottom = {find((L - 1) * L + x) for x in range(L)}
    return bool(left & right) or bool(top & bottom)


def run_trial(L, F, q, rng, want_spanning=False, want_boundary=False):
    n = L * L
    edges = grid_edges(L)
    if want_spanning:
        # reproduce initial culture by reseeding trick: draw initial here and
        # hand it to a local copy of the dynamics via run_axelrod is not
        # possible, so spanning is measured on a paired initial draw using
        # the same rng stream order as run_axelrod's initial draw.
        state = rng.getstate()
        culture0 = [[rng.randrange(q) for _ in range(F)] for _ in range(n)]
        spanning = initial_spanning(culture0, L, F)
        rng.setstate(state)
    else:
        spanning = None
    culture, copies, capped = run_axelrod(n, edges, F, q, rng)
    sizes, per_cell = regions(culture, edges, F)
    out = {"mono": 1 if len(sizes) == 1 else 0, "regions": len(sizes),
           "largest_frac": sizes[0] / n, "copies": copies, "capped": capped,
           "spanning": spanning}
    if want_boundary:
        boundary = [per_cell[y * L + x] for y in range(L) for x in range(L)
                    if x in (0, L - 1) or y in (0, L - 1)]
        interior = [per_cell[y * L + x] for y in range(1, L - 1)
                    for x in range(1, L - 1)]
        out["boundary_mean_size"] = statistics.mean(boundary)
        out["interior_mean_size"] = statistics.mean(interior)
    return out


def batch(label, L, F, q, trials, seed, **kw):
    rng = random.Random(seed)
    rs = [run_trial(L, F, q, rng, **kw) for _ in range(trials)]
    mono = statistics.mean(r["mono"] for r in rs)
    se = math.sqrt(mono * (1 - mono) / trials) if 0 < mono < 1 else 0.0
    print(f"{label} L={L} F={F} q={q} trials={trials} pmono={mono:.3f} se={se:.3f} "
          f"mean_regions={statistics.mean(r['regions'] for r in rs):.2f} "
          f"mean_largest={statistics.mean(r['largest_frac'] for r in rs):.4f} "
          f"capped={sum(r['capped'] for r in rs)}", flush=True)
    return rs


def main():
    r8 = batch("scale", 8, 5, 8, 40, seed=521)
    r16 = batch("scale", 16, 5, 8, 40, seed=522, want_spanning=True)
    r32 = batch("scale", 32, 5, 8, 20, seed=523)
    p = lambda rs: statistics.mean(r["mono"] for r in rs)
    print(f"pmono_L8_minus_L32_q8={p(r8) - p(r32):.3f}")
    span = [r for r in r16 if r["spanning"]]
    nonspan = [r for r in r16 if not r["spanning"]]
    print(f"spanning_trials={len(span)} nonspanning_trials={len(nonspan)}")
    if span and nonspan:
        print(f"pmono_given_spanning={p(span):.3f} pmono_given_nonspanning={p(nonspan):.3f} "
              f"gap={p(span) - p(nonspan):.3f}")
    s8 = batch("density", 8, 5, 20, 40, seed=524)
    s32 = batch("density", 32, 5, 20, 20, seed=525)
    dens = lambda rs, L: statistics.mean(r["regions"] for r in rs) / (L * L)
    larg = lambda rs: statistics.mean(r["largest_frac"] for r in rs)
    print(f"region_density_L32_L8_ratio_q20={dens(s32, 32) / dens(s8, 8):.3f}")
    print(f"largest_frac_L32_L8_ratio_q20={larg(s32) / larg(s8):.3f}")
    b = batch("boundary", 16, 5, 10, 40, seed=526, want_boundary=True)
    ratio = (statistics.mean(r["boundary_mean_size"] for r in b)
             / statistics.mean(r["interior_mean_size"] for r in b))
    print(f"boundary_interior_region_size_ratio_q10={ratio:.3f}")


if __name__ == "__main__":
    main()
