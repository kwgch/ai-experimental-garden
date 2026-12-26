"""exp154 followup (Uncertainty155): locate the Schelling cliff between
tau=0.7 (purification 0.9915, unhappy 0) and tau=0.8 (mixed churn 0.5745,
unhappy 0.812) from exp152. Same rule: 50x50 torus, Moore neighborhood,
unhappy if same-frac < tau, random unhappy agent moves to uniformly
random empty cell, cap 30000 moves.
Conditions: tau=0.72/0.75/0.78 vacancy 0.1; tau=0.8 vacancy 0.3
(does a larger vacancy buffer rescue the cliff?); tau=0.75 alt seed.
"""
import random
import statistics
import sys

L = 50
CAP = 30000


def neighbors(idx):
    x, y = divmod(idx, L)
    return [((x + dx) % L) * L + (y + dy) % L
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0)]


NEI = [neighbors(i) for i in range(L * L)]


def same_frac(grid, idx):
    t = grid[idx]
    same = occ = 0
    for j in NEI[idx]:
        g = grid[j]
        if g >= 0:
            occ += 1
            if g == t:
                same += 1
    return 1.0 if occ == 0 else same / occ


def run(tau, vacancy, rng):
    n = L * L
    n_empty = int(round(vacancy * n))
    n_agents = n - n_empty
    cells = list(range(n))
    rng.shuffle(cells)
    grid = [-1] * n
    for k, idx in enumerate(cells[:n_agents]):
        grid[idx] = k % 2
    empties = cells[n_agents:]
    unhappy = {i for i in range(n)
               if grid[i] >= 0 and same_frac(grid, i) < tau}
    moves = 0
    while moves < CAP and unhappy:
        src = rng.choice(tuple(unhappy))
        ei = rng.randrange(len(empties))
        dst = empties[ei]
        grid[dst] = grid[src]
        grid[src] = -1
        empties[ei] = src
        moves += 1
        for i in {src, dst} | set(NEI[src]) | set(NEI[dst]):
            if grid[i] >= 0 and same_frac(grid, i) < tau:
                unhappy.add(i)
            else:
                unhappy.discard(i)
    fr = [same_frac(grid, i) for i in range(n) if grid[i] >= 0]
    return dict(fin_mean=statistics.mean(fr),
                fin_med=statistics.median(fr),
                fin_unhappy=sum(1 for f in fr if f < tau) / len(fr),
                moves=moves, capped=1 if moves >= CAP else 0)


def summarize(label, rows):
    def agg(key):
        vals = [r[key] for r in rows]
        m = statistics.mean(vals)
        se = statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
        return m, se
    fm, fse = agg("fin_mean")
    fu, fuse = agg("fin_unhappy")
    mv, mvse = agg("moves")
    print(f"{label}: reps={len(rows)} fin_mean={fm:.4f} (SE {fse:.4f}) "
          f"fin_median_of_agents={statistics.mean([r['fin_med'] for r in rows]):.4f} "
          f"fin_unhappy={fu:.4f} (SE {fuse:.4f}) moves_mean={mv:.1f} "
          f"(SE {mvse:.1f}) moves_median={statistics.median([r['moves'] for r in rows]):.0f} "
          f"cap_frac={statistics.mean([r['capped'] for r in rows]):.3f} "
          f"fin_mean_min={min(r['fin_mean'] for r in rows):.4f} "
          f"fin_mean_max={max(r['fin_mean'] for r in rows):.4f}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    reps = 2 if smoke else 16
    base = 154001
    for tau in (0.72, 0.75, 0.78):
        rows = [run(tau, 0.1, random.Random(base + int(tau * 100) * 100 + r))
                for r in range(reps)]
        summarize(f"tau={tau} vacancy=0.1", rows)
    rows = [run(0.8, 0.3, random.Random(base + 9000 + r)) for r in range(reps)]
    summarize("tau=0.8 vacancy=0.3 (robustness)", rows)
    rows = [run(0.75, 0.1, random.Random(777154 + r))
            for r in range(2 if smoke else 8)]
    summarize("tau=0.75 vacancy=0.1 altseed", rows)


if __name__ == "__main__":
    main()
