"""Exp233: parking functions.

n spots in a line, cars arrive with iid preferences, drive forward to
first free spot; fail if none.  Pollak circle trick predicts success
(n+1)^(n-1)/n^n.  Also displacement conditional on success, circle
version, and biased preferences (robustness / asymmetry).
"""
import math
import statistics
import sys

import numpy as np


def simulate(prefs, n_spots, circle=False):
    """prefs: 2D array (trials, cars) of 0-based preferences.
    Returns success bool array, total displacement, max displacement,
    empty spot (circle, -1 otherwise)."""
    trials, cars = prefs.shape
    success = np.zeros(trials, dtype=bool)
    total_disp = np.zeros(trials, dtype=float)
    max_disp = np.zeros(trials, dtype=float)
    empty = np.full(trials, -1, dtype=int)
    for t in range(trials):
        occupied = [False] * n_spots
        ok = True
        td = 0
        md = 0
        for c in range(cars):
            p = int(prefs[t, c])
            spot = -1
            if circle:
                for k in range(n_spots):
                    s = (p + k) % n_spots
                    if not occupied[s]:
                        spot = s
                        disp = k
                        break
            else:
                for s in range(p, n_spots):
                    if not occupied[s]:
                        spot = s
                        disp = s - p
                        break
            if spot < 0:
                ok = False
                break
            occupied[spot] = True
            td += disp
            if disp > md:
                md = disp
        success[t] = ok
        total_disp[t] = td
        max_disp[t] = md
        if circle and ok:
            empty[t] = occupied.index(False)
    return success, total_disp, max_disp, empty


def rate_line(label, success):
    n = len(success)
    p = float(success.mean())
    se = math.sqrt(p * (1 - p) / n)
    print(f"{label}: trials={n} success={p:.5f} SE={se:.5f}")
    return p


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(20261227)
    scale = 0.05 if smoke else 1.0

    def T(x):
        return max(200, int(x * scale))

    # n=20 and n=100 uniform
    prefs20 = rng.integers(0, 20, size=(T(60000), 20))
    s20, _, _, _ = simulate(prefs20, 20)
    p20 = rate_line("uniform n=20", s20)
    print(f"  theory={(21**19)/(20**20):.5f}")

    prefs100 = rng.integers(0, 100, size=(T(60000), 100))
    s100, td, md, _ = simulate(prefs100, 100)
    p100 = rate_line("uniform n=100", s100)
    print(f"  theory={(101**99)/(100**100):.5f} ratio_p100_p20={p100/p20:.4f}")

    # second seed for headline
    rng2 = np.random.default_rng(777)
    s100b, _, _, _ = simulate(rng2.integers(0, 100, size=(T(60000), 100)), 100)
    rate_line("uniform n=100 seed2", s100b)

    # conditional displacement
    td_ok = td[s100]
    md_ok = md[s100]
    if len(td_ok):
        print(f"conditional success count={len(td_ok)} "
              f"total_disp mean={td_ok.mean():.2f} median={np.median(td_ok):.2f} "
              f"sd={td_ok.std(ddof=1):.2f} SE={td_ok.std(ddof=1)/math.sqrt(len(td_ok)):.2f}")
        print(f"max_disp mean={md_ok.mean():.2f} median={np.median(md_ok):.2f} "
              f"sd={md_ok.std(ddof=1):.2f}")
        print(f"total_disp per car mean={td_ok.mean()/100:.3f} "
              f"total_disp/n^1.5={td_ok.mean()/100**1.5:.4f}")

    # m=90 cars, n=100 spots
    s90, _, _, _ = simulate(rng.integers(0, 100, size=(T(40000), 90)), 100)
    rate_line("m=90 n=100", s90)
    print(f"  theory={11*(101**89)/(100**90):.5f}")

    # circle: 100 cars, 101 spots
    sc, tdc, mdc, empty = simulate(
        rng.integers(0, 101, size=(T(30000), 100)), 101, circle=True)
    rate_line("circle 100 cars 101 spots", sc)
    e = empty[sc] + 1  # 1-based position
    print(f"circle empty mean_pos={e.mean():.3f} SE={e.std(ddof=1)/math.sqrt(len(e)):.3f} "
          f"freq_pos1={float((e == 1).mean()):.5f} theory={1/101:.5f}")
    print(f"circle total_disp mean={tdc.mean():.2f} median={np.median(tdc):.2f}")

    # biased preferences robustness
    u = rng.random(size=(T(40000), 100))
    low = np.minimum(99, (100 * u**2).astype(int))
    slow, _, _, _ = simulate(low, 100)
    rate_line("low bias floor(nU^2)", slow)
    u = rng.random(size=(T(40000), 100))
    high = np.minimum(99, (100 * np.sqrt(u)).astype(int))
    shigh, _, _, _ = simulate(high, 100)
    rate_line("high bias floor(n sqrt(U))", shigh)


if __name__ == "__main__":
    main()
