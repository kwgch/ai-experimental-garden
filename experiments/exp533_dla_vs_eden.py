#!/usr/bin/env python3
"""exp533: diffusion-limited aggregation vs Eden (compact) growth.

DLA: walkers launched on circle Rmax+4, killed/relaunched beyond
3*launch+20, large jumps when far from the cluster (jump length
r-Rmax-4 cannot reach the cluster). Stick with prob p on first
adjacency contact (p<1: keep walking, penetrating fjords).
Eden alternative mechanism: uniform choice among perimeter sites.
Rg = sqrt(mean r^2) about the seed; slope = log-log regression of
Rg vs M over checkpoints >= 1000. Landing ratio = r_land/Rmax_before
for the last 1000 particles (median summary: heavy skew possible).
"""
import math
import random
import statistics

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def slope_loglog(points):
    """Least-squares slope of log y vs log x for (x, y) points."""
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den


def _walker_start(rng, rmax):
    rl = rmax + 4.0
    a = rng.uniform(0, 2 * math.pi)
    return int(round(rl * math.cos(a))), int(round(rl * math.sin(a))), rl


def grow_dla(m_target, seed, p_stick=1.0, checkpoints=(500, 1000, 2000, 3000, 4000, 5000)):
    rng = random.Random(seed)
    occ = {(0, 0)}
    rmax = 0.0
    sum_r2 = 0.0
    ck = {}
    land_ratios = []
    while len(occ) < m_target:
        x, y, rl = _walker_start(rng, rmax)
        kill = rl * 3 + 20
        while True:
            if (x + 1, y) in occ or (x - 1, y) in occ or (x, y + 1) in occ or (x, y - 1) in occ:
                if rng.random() < p_stick:
                    break
            r = math.hypot(x, y)
            if r > kill:
                x, y, rl = _walker_start(rng, rmax)
                kill = rl * 3 + 20
                continue
            if r > rmax + 8:
                jump = int(r - rmax - 4)
                if jump > 1:
                    a = rng.uniform(0, 2 * math.pi)
                    x += int(round(jump * math.cos(a)))
                    y += int(round(jump * math.sin(a)))
                    continue
            dx, dy = DIRS[rng.randrange(4)]
            x += dx
            y += dy
            if (x, y) in occ:
                x -= dx
                y -= dy
        r_land = math.hypot(x, y)
        if len(occ) >= m_target - 1000 and rmax > 0:
            land_ratios.append(r_land / rmax)
        occ.add((x, y))
        sum_r2 += x * x + y * y
        if r_land > rmax:
            rmax = r_land
        if len(occ) in checkpoints:
            ck[len(occ)] = (math.sqrt(sum_r2 / len(occ)), rmax)
    return _summarize(occ, ck, land_ratios)


def grow_eden(m_target, seed, checkpoints=(500, 1000, 2000, 3000, 4000, 5000)):
    rng = random.Random(seed)
    occ = {(0, 0)}
    perim = {(1, 0), (-1, 0), (0, 1), (0, -1)}
    perim_list = list(perim)
    rmax = 0.0
    sum_r2 = 0.0
    ck = {}
    land_ratios = []
    while len(occ) < m_target:
        i = rng.randrange(len(perim_list))
        x, y = perim_list[i]
        perim_list[i] = perim_list[-1]
        perim_list.pop()
        perim.discard((x, y))
        r_land = math.hypot(x, y)
        if len(occ) >= m_target - 1000 and rmax > 0:
            land_ratios.append(r_land / rmax)
        occ.add((x, y))
        sum_r2 += x * x + y * y
        if r_land > rmax:
            rmax = r_land
        for dx, dy in DIRS:
            nb = (x + dx, y + dy)
            if nb not in occ and nb not in perim:
                perim.add(nb)
                perim_list.append(nb)
        if len(occ) in checkpoints:
            ck[len(occ)] = (math.sqrt(sum_r2 / len(occ)), rmax)
    return _summarize(occ, ck, land_ratios)


def _summarize(occ, ck, land_ratios):
    pts = [(m, rg) for m, (rg, _) in sorted(ck.items()) if m >= 1000]
    if len(pts) < 2:
        pts = [(m, rg) for m, (rg, _) in sorted(ck.items())]
    pts_short = [(m, rg) for m, (rg, _) in sorted(ck.items()) if 1000 <= m <= 3000]
    if len(pts_short) < 2:
        pts_short = pts
    num = den = 0.0
    for x, y in occ:
        r2 = x * x + y * y
        if r2 > 0:
            cos4 = (x * x - y * y) ** 2 / (r2 * r2) * 2 - 1  # cos(4 theta)
            num += r2 * cos4
            den += r2
    m_final = max(ck)
    rg_final, rmax_final = ck[m_final]
    inner = sum(1 for x, y in occ if math.hypot(x, y) < 0.5 * rmax_final) / len(occ)
    return {
        "ck": ck,
        "slope": slope_loglog(pts),
        "slope_1000_3000": slope_loglog(pts_short),
        "rg_final": rg_final,
        "rmax_final": rmax_final,
        "land_median": statistics.median(land_ratios),
        "land_mean": statistics.mean(land_ratios),
        "aniso4": num / den if den else 0.0,
        "inner_frac": inner,
    }


def _report(name, rows):
    def ms(key):
        vals = [r[key] for r in rows]
        se = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return f"{statistics.mean(vals):.4f}(SE{se:.4f})"
    print(f"{name}: slope={ms('slope')} slope1000-3000={ms('slope_1000_3000')} "
          f"Rg={ms('rg_final')} Rmax={ms('rmax_final')} "
          f"land_med={ms('land_median')} land_mean={ms('land_mean')} "
          f"aniso4={ms('aniso4')} inner_frac={ms('inner_frac')}")
    for r in rows:
        print(f"  seed slope={r['slope']:.4f} Rg={r['rg_final']:.2f} "
              f"land_med={r['land_median']:.3f} aniso4={r['aniso4']:.4f}")


def main():
    dla = [grow_dla(5000, seed=5330 + i) for i in range(6)]
    _report("DLA p=1 M5000 x6", dla)
    eden = [grow_eden(5000, seed=5330 + i) for i in range(6)]
    _report("Eden M5000 x6", eden)
    lowp = [grow_dla(3000, seed=5340 + i, p_stick=0.1,
                     checkpoints=(500, 1000, 2000, 3000)) for i in range(4)]
    _report("DLA p=0.1 M3000 x4", lowp)
    print(f"slope gap DLA-Eden = {statistics.mean([r['slope'] for r in dla]) - statistics.mean([r['slope'] for r in eden]):.4f}")
    print(f"Rg ratio DLA/Eden = {statistics.mean([r['rg_final'] for r in dla]) / statistics.mean([r['rg_final'] for r in eden]):.4f}")
    print(f"slope diff p1(1000-3000) - p0.1 = {statistics.mean([r['slope_1000_3000'] for r in dla]) - statistics.mean([r['slope_1000_3000'] for r in lowp]):.4f}")


if __name__ == "__main__":
    main()
