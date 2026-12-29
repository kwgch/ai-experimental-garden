#!/usr/bin/env python3
"""exp508 follow-up: KJMA grain-size distribution and rate scaling.

Base I=3/pi (exp507). Grain density n=I*Gamma(1/3)/3=0.853/unit area,
mean grain area 1.173. Scaling I->8I: density x4 (I^(2/3)), mean area /4;
I->I/8: density /4. Diffusion-controlled growth r=sqrt(2D(t-s)) with
D=1/3 matched at X(1) gives X=1-exp(-t^2) (exponent 2, not 3).
Grain areas: owner-cell counts for centres in interior [3,17]^2 (base /
diffusion) to avoid boundary truncation; scaling arms use centre density
plus interior areas with margin scaled to grain size.
"""
import math
import sys

import numpy as np

S = 20.0
G = 400
CELL = S / G
I_RATE = 3.0 / math.pi


def simulate(rng, i_factor=1.0, tmax=2.0, margin=2.0, diffusion=False):
    rate = I_RATE * i_factor
    span = S + 2 * margin
    n = rng.poisson(rate * span ** 2 * tmax)
    births = rng.uniform(0.0, tmax, n)
    centres = rng.uniform(-margin, S + margin, (n, 2))
    arrival = np.full((G, G), np.inf)
    owner = np.full((G, G), -1, dtype=np.int32)
    coords = (np.arange(G) + 0.5) * CELL
    for j in range(n):
        cx, cy = centres[j]
        s = births[j]
        if diffusion:
            r = math.sqrt(2.0 / 3.0 * max(tmax - s, 0.0))
        else:
            r = tmax - s
        if r <= 0:
            continue
        i0 = max(0, int((cx - r) / CELL)); i1 = min(G, int((cx + r) / CELL) + 1)
        j0 = max(0, int((cy - r) / CELL)); j1 = min(G, int((cy + r) / CELL) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        dx = coords[i0:i1] - cx
        dy = coords[j0:j1] - cy
        d2 = dx[None, :] ** 2 + dy[:, None] ** 2
        cand = s + (1.5 * d2 if diffusion else np.sqrt(d2))
        sub = arrival[j0:j1, i0:i1]
        better = cand < sub
        if better.any():
            sub[better] = cand[better]
            own = owner[j0:j1, i0:i1]
            own[better] = j
    # phantom: covered by earlier nucleus at birth time
    order = np.argsort(births)
    c, b = centres[order], births[order]
    phantom_sorted = np.zeros(n, dtype=bool)
    for k in range(1, n):
        dx = c[:k, 0] - c[k, 0]
        dy = c[:k, 1] - c[k, 1]
        d2 = dx ** 2 + dy ** 2
        reach = b[:k] + (1.5 * d2 if diffusion else np.sqrt(d2))
        if np.any(reach < b[k]):
            phantom_sorted[k] = True
    phantom = np.zeros(n, dtype=bool)
    phantom[order] = phantom_sorted
    inside = ((centres[:, 0] >= 0) & (centres[:, 0] < S)
              & (centres[:, 1] >= 0) & (centres[:, 1] < S))
    density = float(np.sum(inside & ~phantom) / S ** 2)
    xs = {f"X{t}": float(np.mean(arrival <= t)) for t in (0.5, 1.0, 1.5)}
    # grain areas for interior centres
    lo = 3.0 if i_factor >= 1 else 5.0
    interior = ((centres[:, 0] >= lo) & (centres[:, 0] < S - lo)
                & (centres[:, 1] >= lo) & (centres[:, 1] < S - lo)
                & ~phantom)
    counts = np.bincount(owner.ravel() + 1, minlength=n + 1)[1:]
    areas = counts[interior] * CELL ** 2
    keep = areas > 0
    return {"density": density, **xs,
            "areas": areas[keep], "births": births[interior][keep]}


def summarise(name, rows):
    dens = np.array([r["density"] for r in rows])
    print(f"arm={name} reps={len(rows)} density mean={dens.mean():.4f} "
          f"se={dens.std(ddof=1)/math.sqrt(len(rows)):.4f}", flush=True)
    for t in (0.5, 1.0, 1.5):
        vals = np.array([r[f"X{t}"] for r in rows])
        print(f"  X{t} mean={vals.mean():.4f} "
              f"se={vals.std(ddof=1)/math.sqrt(len(rows)):.4f}", flush=True)
    areas = np.concatenate([r["areas"] for r in rows])
    births = np.concatenate([r["births"] for r in rows])
    if len(areas):
        srt = np.sort(areas)[::-1]
        k10 = max(1, int(round(0.1 * len(areas))))
        late = births > 1.0
        print(f"  grains={len(areas)} area mean={areas.mean():.4f} "
              f"median={np.median(areas):.4f} "
              f"mean/median={areas.mean()/np.median(areas):.4f} "
              f"cv={areas.std()/areas.mean():.4f} max={areas.max():.4f}",
              flush=True)
        print(f"  top10pct_area_share={srt[:k10].sum()/areas.sum():.4f} "
              f"born_gt1_frac={late.mean():.4f} "
              f"born_gt1_area_share={areas[late].sum()/areas.sum():.4f}",
              flush=True)
        if late.any() and (~late).any():
            print(f"  mean_area born<=0.5: {areas[births<=0.5].mean():.4f} "
                  f"born>1: {areas[late].mean():.4f}", flush=True)
        print(f"  corr(birth,log area)="
              f"{np.corrcoef(births, np.log(areas))[0,1]:.4f}", flush=True)
    return dens.mean(), areas.mean() if len(areas) else float("nan")


def main():
    smoke = "--smoke" in sys.argv
    reps = 3 if smoke else 24
    base = [simulate(np.random.default_rng(508000 + i)) for i in range(reps)]
    bd, ba = summarise("base", base)
    hi = [simulate(np.random.default_rng(508100 + i), i_factor=8.0,
                   tmax=1.0, margin=1.0) for i in range(reps)]
    hd, ha = summarise("I_x8", hi)
    lo = [simulate(np.random.default_rng(508200 + i), i_factor=1 / 8,
                   tmax=4.0, margin=4.0) for i in range(reps)]
    ld, la = summarise("I_div8", lo)
    dif = [simulate(np.random.default_rng(508300 + i), diffusion=True)
           for i in range(reps)]
    summarise("diffusion", dif)
    print(f"ratios density hi/base={hd/bd:.4f} lo/base={ld/bd:.4f} "
          f"area hi/base={ha/ba:.4f} lo/base={la/ba:.4f}", flush=True)


if __name__ == "__main__":
    main()
