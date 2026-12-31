#!/usr/bin/env python3
"""exp633: Schelling segregation from a weak same-type preference.

50x50 torus, density 0.9, two equal types. An agent is unhappy if the
same-type share among occupied neighbours is < tau; unhappy agents move
to a uniformly random vacancy (sequential sweeps). Alternative mechanism:
tau=0 (no preference, random placement). Robustness: von Neumann
neighbourhood and density 0.7.
"""
import random
import statistics
import sys

MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
VONNEUMANN = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def same_share(grid, n, x, y, offsets):
    t = grid[x][y]
    same = occ = 0
    for dx, dy in offsets:
        v = grid[(x + dx) % n][(y + dy) % n]
        if v >= 0:
            occ += 1
            if v == t:
                same += 1
    return (same / occ) if occ else 1.0


def run_one(n=50, density=0.9, tau=0.3, offsets=MOORE, seed=0, max_sweeps=100):
    rng = random.Random(seed)
    cells = [(x, y) for x in range(n) for y in range(n)]
    rng.shuffle(cells)
    n_agents = int(round(density * n * n))
    grid = [[-1] * n for _ in range(n)]
    vacancies = []
    for i, (x, y) in enumerate(cells):
        if i < n_agents:
            grid[x][y] = i % 2  # equal types, shuffled positions
        else:
            vacancies.append((x, y))
    moves = 0
    sweeps = 0
    for sweep in range(max_sweeps):
        sweeps = sweep + 1
        unhappy = [(x, y) for x in range(n) for y in range(n)
                   if grid[x][y] >= 0 and same_share(grid, n, x, y, offsets) < tau]
        if not unhappy:
            break
        rng.shuffle(unhappy)
        moved = 0
        for x, y in unhappy:
            t = grid[x][y]
            if t < 0 or same_share(grid, n, x, y, offsets) >= tau:
                continue
            j = rng.randrange(len(vacancies))
            vx, vy = vacancies[j]
            grid[vx][vy] = t
            grid[x][y] = -1
            vacancies[j] = (x, y)
            moves += 1
            moved += 1
        if moved == 0:
            break
    shares = [same_share(grid, n, x, y, offsets)
              for x in range(n) for y in range(n) if grid[x][y] >= 0]
    unhappy_frac = sum(1 for s in shares if s < tau) / len(shares)
    return {
        "mean_share": statistics.fmean(shares),
        "median_share": statistics.median(shares),
        "unhappy_frac": unhappy_frac,
        "moves": moves,
        "sweeps": sweeps,
        "n_agents": len(shares),
    }


def condition(label, reps, **kw):
    rows = [run_one(seed=1000 + i, **kw) for i in range(reps)]
    ms = [r["mean_share"] for r in rows]
    meds = [r["median_share"] for r in rows]
    un = [r["unhappy_frac"] for r in rows]
    mv = [r["moves"] for r in rows]
    sd = statistics.stdev(ms) if reps > 1 else 0.0
    print(f"{label}: mean_share={statistics.fmean(ms):.4f} sd={sd:.4f} "
          f"se={sd / reps ** 0.5:.4f} median_share_med={statistics.median(meds):.4f} "
          f"unhappy={statistics.fmean(un):.4f} moves_med={statistics.median(mv):.0f} "
          f"moves_mean={statistics.fmean(mv):.0f}", flush=True)
    return rows


def main():
    smoke = "--smoke" in sys.argv
    reps = 3 if smoke else 30
    n = 20 if smoke else 50
    condition("tau0.0_alt", reps, n=n, tau=0.0)
    condition("tau0.3_main", reps, n=n, tau=0.3)
    condition("tau0.5", reps, n=n, tau=0.5)
    condition("tau0.3_vonneumann", reps, n=n, tau=0.3, offsets=VONNEUMANN)
    condition("tau0.3_density0.7", reps, n=n, tau=0.3, density=0.7)


if __name__ == "__main__":
    main()
