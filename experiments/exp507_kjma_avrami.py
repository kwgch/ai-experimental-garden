#!/usr/bin/env python3
"""exp507: KJMA/Avrami nucleation-and-growth with impingement.

Continuous nucleation rate I=3/pi per unit area/time, radial growth v=1.
Extended fraction X_ext(t)=I*pi*t^3/3=t^3, KJMA X=1-exp(-t^3).
Arms: continuous / site-saturated matched at t=1 (X=1-exp(-t^2)) /
anisotropic ellipse growth aspect 2 with same area rate (robustness).
Arrival-time field = min_j (birth_j + dist(cell, centre_j)); nuclei
born inside already-transformed area are phantoms (never own area).
Domain 20x20, grid 400x400, nuclei in expanded [-2,22]^2.
"""
import math
import sys

import numpy as np

S = 20.0
G = 400
CELL = S / G
I_RATE = 3.0 / math.pi
TMAX = 2.0
MARGIN = 2.0


def analytic_x(t, mode="cont"):
    if mode == "cont":
        return 1.0 - math.exp(-t ** 3)
    return 1.0 - math.exp(-t * t)  # site-saturated / diffusion shape


def arrival_field(centres, births, mode="cont"):
    """centres (n,2) in domain coords, births (n,). Returns arrival, owner."""
    arrival = np.full((G, G), np.inf)
    owner = np.full((G, G), -1, dtype=np.int32)
    coords = (np.arange(G) + 0.5) * CELL
    for j in range(len(births)):
        cx, cy = centres[j]
        s = births[j]
        r = TMAX - s
        if r <= 0:
            continue
        rx = r * math.sqrt(2.0) if mode == "aniso" else r
        ry = r / math.sqrt(2.0) if mode == "aniso" else r
        i0 = max(0, int((cx - rx) / CELL))
        i1 = min(G, int((cx + rx) / CELL) + 1)
        j0 = max(0, int((cy - ry) / CELL))
        j1 = min(G, int((cy + ry) / CELL) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        dx = coords[i0:i1] - cx
        dy = coords[j0:j1] - cy
        if mode == "aniso":
            cand = s + np.sqrt((dx[None, :] / math.sqrt(2.0)) ** 2
                               + (dy[:, None] * math.sqrt(2.0)) ** 2)
        else:
            cand = s + np.sqrt(dx[None, :] ** 2 + dy[:, None] ** 2)
        sub = arrival[j0:j1, i0:i1]
        better = cand < sub
        if better.any():
            sub[better] = cand[better]
            own = owner[j0:j1, i0:i1]
            own[better] = j
    return arrival, owner


def phantom_mask(centres, births, mode="cont"):
    """True if centre already covered by an earlier-born nucleus at birth."""
    n = len(births)
    phantom = np.zeros(n, dtype=bool)
    order = np.argsort(births)
    c = centres[order]
    b = births[order]
    for k in range(n):
        if k == 0:
            continue
        dx = c[:k, 0] - c[k, 0]
        dy = c[:k, 1] - c[k, 1]
        if mode == "aniso":
            d = np.sqrt((dx / math.sqrt(2.0)) ** 2 + (dy * math.sqrt(2.0)) ** 2)
        else:
            d = np.sqrt(dx ** 2 + dy ** 2)
        if np.any(b[:k] + d < b[k]):
            phantom[order[k]] = True
    return phantom


def one_rep(rng, mode="cont"):
    span = S + 2 * MARGIN
    if mode == "sitesat":
        mean_n = (1.0 / math.pi) * span ** 2
        n = rng.poisson(mean_n)
        births = np.zeros(n)
    else:
        n = rng.poisson(I_RATE * span ** 2 * TMAX)
        births = rng.uniform(0.0, TMAX, n)
    centres = rng.uniform(-MARGIN, S + MARGIN, (n, 2))
    arrival, owner = arrival_field(centres, births,
                                   "aniso" if mode == "aniso" else "cont")
    out = {f"X{t}": float(np.mean(arrival <= t)) for t in (0.5, 1.0, 1.5, 2.0)}
    if mode != "sitesat":
        ph = phantom_mask(centres, births,
                          "aniso" if mode == "aniso" else "cont")
        out["phantom_frac"] = float(np.mean(ph)) if n else 0.0
        inside = ((centres[:, 0] >= 0) & (centres[:, 0] < S)
                  & (centres[:, 1] >= 0) & (centres[:, 1] < S))
        out["grain_density"] = float(np.sum(inside & ~ph) / S ** 2)
        out["nuclei_density_t2"] = float(np.sum(inside) / S ** 2)
    return out


def main():
    smoke = "--smoke" in sys.argv
    reps = {"cont": 4, "sitesat": 2, "aniso": 2} if smoke else \
        {"cont": 32, "sitesat": 16, "aniso": 16}
    for mode in ("cont", "sitesat", "aniso"):
        rng = np.random.default_rng(507001 if mode == "cont" else
                                    507002 if mode == "sitesat" else 507003)
        rows = [one_rep(rng, mode) for _ in range(reps[mode])]
        print(f"mode={mode} reps={reps[mode]}", flush=True)
        for key in rows[0]:
            vals = np.array([r[key] for r in rows])
            se = vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            print(f"  {key} mean={vals.mean():.4f} se={se:.4f} "
                  f"sd={vals.std(ddof=1):.4f}", flush=True)


if __name__ == "__main__":
    main()
