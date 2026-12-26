"""exp152 followup (Uncertainty152): Schelling tau=0.6/0.7/0.8 -- where does
satisfaction become impossible? Same rule as exp149: 50x50 torus, vacancy v,
Moore neighborhood (8 slots, empty excluded), unhappy if same-frac < tau,
random unhappy agent moves to uniformly random empty cell, cap 30000.
Straight boundary gives 5/8=0.625, so tau>0.625 needs vacancy buffers.
Robustness: vacancy 0.3 at tau=0.7.
"""
import random
import statistics
import sys

L = 50
CAP = 30000


def neighbors(idx):
    x, y = divmod(idx, L)
    out = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            out.append(((x + dx) % L) * L + (y + dy) % L)
    return out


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
    if occ == 0:
        return 1.0
    return same / occ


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

    def metrics():
        fr = [same_frac(grid, i) for i in range(n) if grid[i] >= 0]
        unhappy = sum(1 for f in fr if f < tau) / len(fr)
        return statistics.mean(fr), statistics.median(fr), unhappy

    init_mean, _, init_unhappy = metrics()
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
        affected = {src, dst} | set(NEI[src]) | set(NEI[dst])
        for i in affected:
            if grid[i] >= 0 and same_frac(grid, i) < tau:
                unhappy.add(i)
            else:
                unhappy.discard(i)
    fin_mean, fin_med, fin_unhappy = metrics()
    return dict(init_mean=init_mean, init_unhappy=init_unhappy,
                fin_mean=fin_mean, fin_med=fin_med,
                fin_unhappy=fin_unhappy, moves=moves,
                capped=1 if moves >= CAP else 0)


def summarize(label, rows):
    def agg(key):
        vals = [r[key] for r in rows]
        m = statistics.mean(vals)
        se = (statistics.stdev(vals) / len(vals) ** 0.5) if len(vals) > 1 else 0.0
        return m, se
    fm, fse = agg("fin_mean")
    fmed, _ = agg("fin_med")
    fu, fuse = agg("fin_unhappy")
    mv, mvse = agg("moves")
    cap_frac = statistics.mean([r["capped"] for r in rows])
    print(f"{label}: reps={len(rows)} fin_mean={fm:.4f} (SE {fse:.4f}) "
          f"fin_median_of_agents={fmed:.4f} fin_unhappy={fu:.4f} "
          f"(SE {fuse:.4f}) moves_mean={mv:.1f} (SE {mvse:.1f}) "
          f"moves_median={statistics.median([r['moves'] for r in rows]):.0f} "
          f"cap_frac={cap_frac:.3f}", flush=True)
    return fm, fu, mv


def main():
    smoke = "--smoke" in sys.argv
    reps = 2 if smoke else 16
    base = 152001
    for tau in (0.6, 0.7, 0.8):
        rows = [run(tau, 0.1, random.Random(base + 1000 * int(tau * 10) + r))
                for r in range(reps)]
        summarize(f"tau={tau} vacancy=0.1", rows)
    rows_alt = [run(0.7, 0.1, random.Random(777152 + r))
                for r in range(2 if smoke else 8)]
    summarize("tau=0.7 vacancy=0.1 altseed", rows_alt)
    rows_v = [run(0.7, 0.3, random.Random(base + 5000 + r))
              for r in range(reps)]
    summarize("tau=0.7 vacancy=0.3 (robustness)", rows_v)


if __name__ == "__main__":
    main()
