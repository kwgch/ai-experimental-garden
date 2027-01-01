#!/usr/bin/env python3
"""exp752: ash density size scaling, torus boundary, Day & Night rule."""
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp751_life_ash import LIFE_B, LIFE_S, _count_planes, _eq, step_dead

DN_B, DN_S = {3, 6, 7, 8}, {3, 4, 6, 7, 8}  # Day & Night, complement-symmetric


def step_torus(state, W, H, birth, survive):
    mask = (1 << (W * H)) - 1
    col0 = sum(1 << (y * W) for y in range(H))
    col_last = col0 << (W - 1)
    s = state & mask

    def h_plus(x):   # neighbour at x-1
        return (((x << 1) & ~col0) | ((x & col_last) >> (W - 1))) & mask

    def h_minus(x):  # neighbour at x+1
        return (((x >> 1) & ~col_last) | ((x & col0) << (W - 1))) & mask

    def v_plus(x):
        return ((x << W) | (x >> ((H - 1) * W))) & mask

    def v_minus(x):
        return ((x >> W) | (x << ((H - 1) * W))) & mask

    vp, vm = v_plus(s), v_minus(s)
    planes = [h_plus(s), h_minus(s), vp, vm,
              h_plus(vp), h_minus(vp), h_plus(vm), h_minus(vm)]
    bits = _count_planes(planes, mask)
    nxt = 0
    for k in birth:
        nxt |= _eq(bits, k, mask) & ~s
    for k in survive:
        nxt |= _eq(bits, k, mask) & s
    return nxt & mask


def run_soup(rng, W, H, p, birth, survive, cap=3000, snapshot=None, torus=False):
    stride = W if torus else W + 2
    offset = 0 if torus else 1
    state = 0
    for c in rng.sample(range(W * H), round(p * W * H)):
        y, x = divmod(c, W)
        state |= 1 << (y * stride + x + offset)
    step = step_torus if torus else step_dead
    seen, densities, snap = {}, [], None
    gen = 0
    while gen <= cap:
        if snapshot is not None and gen == snapshot:
            snap = state.bit_count() / (W * H)
        if state in seen:
            start = seen[state]
            return (statistics.fmean(densities[start:gen]), start,
                    gen - start, True, snap)
        seen[state] = gen
        densities.append(state.bit_count() / (W * H))
        state = step(state, W, H, birth, survive)
        gen += 1
    return densities[-1], cap, 0, False, snap


def summarize(label, results):
    ash = [r[0] for r in results]
    stab = [r[1] for r in results if r[3]]
    se = statistics.pstdev(ash) / len(ash) ** 0.5
    print(f"{label}: reps={len(results)} ash_mean={statistics.fmean(ash):.5f} "
          f"ash_median={statistics.median(ash):.5f} ash_se={se:.5f} "
          f"stabilized_frac={len(stab)/len(results):.3f}", flush=True)
    if stab:
        ss = sorted(stab)
        print(f"  stab_gen mean={statistics.fmean(stab):.1f} "
              f"median={statistics.median(stab):.1f} p90={ss[int(0.9*len(ss))]} "
              f"max={ss[-1]} mean/median="
              f"{statistics.fmean(stab)/statistics.median(stab):.3f}", flush=True)
    return statistics.fmean(ash), (statistics.median(stab) if stab else None)


def main():
    rng = random.Random(752001)
    means, medians = {}, {}
    for L, reps in ((32, 200), (64, 120), (128, 80), (256, 30)):
        res = [run_soup(rng, L, L, 0.5, LIFE_B, LIFE_S) for _ in range(reps)]
        means[L], medians[L] = summarize(f"Life dead L={L}", res)
    print(f"ash L256/L128={means[256]/means[128]:.3f} "
          f"L32/L128={means[32]/means[128]:.3f} L64/L128={means[64]/means[128]:.3f}")
    print(f"stab median L256/L64={medians[256]/medians[64]:.3f}")
    res = [run_soup(rng, 64, 64, 0.5, LIFE_B, LIFE_S, cap=2000, torus=True)
           for _ in range(60)]
    torus_mean, _ = summarize("Life torus L=64 cap2000", res)
    print(f"torus/dead ash ratio L64 = {torus_mean/means[64]:.3f}")
    res = [run_soup(rng, 128, 128, 0.5, DN_B, DN_S, cap=2000, snapshot=500)
           for _ in range(40)]
    dn_mean, _ = summarize("DayNight dead L=128 cap2000", res)
    snaps = [r[4] for r in res if r[4] is not None]
    print(f"DayNight density@500 mean={statistics.fmean(snaps):.5f} "
          f"median={statistics.median(snaps):.5f} n_snap={len(snaps)} "
          f"ratio_to_life_ash128={statistics.fmean(snaps)/means[128]:.2f}")


if __name__ == "__main__":
    main()
