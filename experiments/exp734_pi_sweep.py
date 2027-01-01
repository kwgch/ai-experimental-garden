#!/usr/bin/env python3
"""exp734: 追試 — Ki・飽和上限・クランプ水準・遅延・ノイズ掃引 (転移E×L系)。"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp733_pi_windup import simulate, jitter_reps


def main():
    base_aw = simulate(anti_windup=True)
    print(f"base AW peak={base_aw['peak']:.4f} iae={base_aw['iae']:.3f}")
    for ki in [0.1, 0.3, 1.0]:
        n = simulate(ki=ki)
        a = simulate(ki=ki, anti_windup=True)
        print(f"Ki={ki}: noAW peak={n['peak']:.4f} iae={n['iae']:.3f} "
              f"settling={n['settling']:.1f} KiI@cross={n['ki_i_at_crossing']} | "
              f"AW peak={a['peak']:.4f} iae={a['iae']:.3f}")
    for umax in [1.05, 1.2, 2.0]:
        n = simulate(umax=umax)
        a = simulate(umax=umax, anti_windup=True)
        print(f"umax={umax}: noAW peak={n['peak']:.4f} iae={n['iae']:.3f} "
              f"settling={n['settling']:.1f} sat_time={n['sat_time']:.1f} | "
              f"AW peak={a['peak']:.4f} iae={a['iae']:.3f}")
    iaes = []
    for factor in [0.8, 1.0, 1.2]:
        a = simulate(anti_windup=True, clamp_level=1.2 * factor)
        iaes.append(a["iae"])
        print(f"clamp x{factor}: AW peak={a['peak']:.4f} iae={a['iae']:.3f} "
              f"settling={a['settling']:.1f}")
    print(f"clamp IAE max/min={max(iaes) / min(iaes):.3f}")
    for delay in [1.0, 3.0, 5.0]:
        n = simulate(delay=delay)
        a = simulate(delay=delay, anti_windup=True)
        print(f"delay={delay}: noAW peak={n['peak']:.4f} settling={n['settling']:.1f} | "
              f"AW peak={a['peak']:.4f} settling={a['settling']:.1f} "
              f"diff={n['peak'] - a['peak']:.4f}")
    peaks = jitter_reps(seed=734, anti_windup=True, noise_sigma=0.02)
    print(f"noise+jitter AW peak: mean={statistics.fmean(peaks):.4f} "
          f"median={statistics.median(peaks):.4f} sd={statistics.pstdev(peaks):.4f} "
          f"mean/baseAW={statistics.fmean(peaks) / base_aw['peak']:.4f}")


if __name__ == "__main__":
    main()
