"""exp333: Langton ant highway onset distribution.
Sparse black-cell set. Highway detection: position drift over 104 steps is
(+-2,+-2) with same heading, sustained 5 cycles; onset by scanning back.
Conditions: empty board, mirror rule, single black cell, random initial
black cells in 21x21 box at densities .05/.1/.3/.5, reps=40, cap=100000.
Center check: box size, density, reps, cap explicit; onset median/mean/q90
separated (right tail makes mean fragile), reach rate with binomial SE.
Alternative mechanism: diffusive escape -> exponential tail, monotone density.
"""
import math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 333
DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # N E S W


def run_ant(black, cap, mirror=False):
    """Return (onset, period_drift) or (None, None). black: set of (x,y)."""
    black = set(black)
    x = y = 0
    heading = 0
    pos = [(0, 0)]
    heads = [0]
    for t in range(1, cap + 1):
        cell = (x, y)
        if cell in black:
            black.discard(cell)
            heading = (heading + (1 if mirror else -1)) % 4  # black: turn L (mirror R)
        else:
            black.add(cell)
            heading = (heading + (-1 if mirror else 1)) % 4  # white: turn R (mirror L)
        dx, dy = DIRS[heading]
        x += dx; y += dy
        pos.append((x, y)); heads.append(heading)
        if t >= 520:
            drift = (x - pos[t - 104][0], y - pos[t - 104][1])
            if abs(drift[0]) == 2 and abs(drift[1]) == 2 and heads[t - 104] == heading:
                ok = True
                for k in range(2, 6):
                    if (x - pos[t - 104 * k][0], y - pos[t - 104 * k][1]) != (drift[0] * k, drift[1] * k) \
                            or heads[t - 104 * k] != heading:
                        ok = False; break
                if ok:
                    onset = t - 520
                    while onset > 0:
                        s = onset - 1
                        if (pos[s + 104][0] - pos[s][0], pos[s + 104][1] - pos[s][1]) == drift \
                                and heads[s + 104] == heads[s]:
                            onset = s
                        else:
                            break
                    return onset, drift
    return None, None


def summ(name, onsets, reps):
    reached = [o for o in onsets if o is not None]
    rate = len(reached) / reps
    se = math.sqrt(max(rate * (1 - rate), 0) / reps)
    if reached:
        med = statistics.median(reached); mean = statistics.mean(reached)
        q90 = sorted(reached)[min(len(reached) - 1, int(0.9 * len(reached)))]
        print(f"{name} reach={rate:.3f} SE={se:.3f} median={med:.0f} mean={mean:.0f} "
              f"mean/median={mean/med:.3f} q90={q90} q90/median={q90/med:.3f} "
              f"min={min(reached)} max={max(reached)} reps={reps}")
        return med
    print(f"{name} reach={rate:.3f} reps={reps}")
    return None


def main():
    reps = max(4, int(40 * SCALE))
    cap = 100000
    print(f"box=21x21 reps={reps} cap={cap} seed={SEED}")
    onset, drift = run_ant(set(), cap)
    print(f"empty onset={onset} drift104={drift}")
    onset_m, drift_m = run_ant(set(), cap, mirror=True)
    print(f"mirror empty onset={onset_m} drift104={drift_m}")
    onset1, drift1 = run_ant({(0, 0)}, cap)
    print(f"single_black onset={onset1} drift104={drift1}")
    rng = random.Random(SEED)
    medians = {}
    for dens in [0.05, 0.1, 0.3, 0.5]:
        onsets = []
        for _ in range(reps):
            black = {(i, j) for i in range(-10, 11) for j in range(-10, 11)
                     if rng.random() < dens}
            o, _ = run_ant(black, cap)
            onsets.append(o)
        medians[dens] = summ(f"dens={dens}", onsets, reps)
    if medians.get(0.1) and medians.get(0.5):
        print(f"median_ratio_dens0.5_over_0.1={medians[0.5]/medians[0.1]:.3f}")


if __name__ == "__main__":
    main()
