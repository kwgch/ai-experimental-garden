#!/usr/bin/env python3
"""exp733: 転移E×L PI制御の積分ワインドアップ。

一次遅れplant (tau=10, 利得1) にPI制御 (Kp=1.5, Ki=0.3)、
アクチュエータ飽和 |u|<=1.2、目標ステップ0->1。
飽和中も積分器が誤差を積み続ける「隠れ負債」(モチーフL)と、
クランプ型アンチワインドアップという小さな修正の救済(モチーフE)を測る。
代替機構: P制御のみ (偏差0.40のはず)。
頑健性: tau=5 / plant利得1.5。ジッタreps200で平均/中央値。
"""
import math
import random
import statistics

DT = 0.01
T = 250.0


def simulate(kp=1.5, ki=0.3, tau=10.0, gain=1.0, umax=1.2,
             anti_windup=False, clamp_level=None, delay=0.0,
             noise_sigma=0.0, rng=None, dt=DT, t_end=T):
    """Return metrics dict for a unit-step PI loop with saturation."""
    if clamp_level is None:
        clamp_level = umax
    steps = int(t_end / dt)
    delay_steps = int(round(delay / dt))
    u_buffer = [0.0] * delay_steps
    y = 0.0
    integ = 0.0
    peak = 0.0
    iae = 0.0
    last_outside = 0.0
    ki_i_at_crossing = None
    sat_time = 0.0
    tail = []
    for k in range(steps):
        t = k * dt
        y_meas = y + (rng.gauss(0.0, noise_sigma) if noise_sigma else 0.0)
        e = 1.0 - y_meas
        integ += e * dt
        if anti_windup and ki > 0:
            lim = clamp_level / ki
            integ = max(-lim, min(lim, integ))
        u_raw = kp * e + ki * integ
        u = max(-umax, min(umax, u_raw))
        if abs(u_raw) > umax:
            sat_time += dt
        if delay_steps:
            u_buffer.append(u)
            u_plant = u_buffer.pop(0)
        else:
            u_plant = u
        y += dt * (gain * u_plant - y) / tau
        e_true = 1.0 - y
        iae += abs(e_true) * dt
        if y > peak:
            peak = y
        if abs(e_true) >= 0.02:
            last_outside = t
        if ki_i_at_crossing is None and y >= 1.0:
            ki_i_at_crossing = ki * integ
        if t >= t_end - 10.0:
            tail.append(y)
    return {
        "peak": peak,
        "iae": iae,
        "settling": last_outside,
        "final_y": statistics.fmean(tail),
        "ki_i_at_crossing": ki_i_at_crossing,
        "sat_time": sat_time,
    }


def jitter_reps(reps=200, seed=733, anti_windup=False, noise_sigma=0.0):
    rng = random.Random(seed)
    peaks = []
    for _ in range(reps):
        f = lambda: math.exp(rng.gauss(0.0, 0.2))
        m = simulate(kp=1.5 * f(), ki=0.3 * f(), tau=10.0 * f(),
                     umax=1.2 * f(), anti_windup=anti_windup,
                     noise_sigma=noise_sigma, rng=rng)
        peaks.append(m["peak"])
    return peaks


def main():
    p_only = simulate(ki=0.0)
    no_aw = simulate()
    aw = simulate(anti_windup=True)
    print(f"P-only: final_y={p_only['final_y']:.4f} "
          f"offset={1 - p_only['final_y']:.4f} peak={p_only['peak']:.4f}")
    for name, m in [("PI noAW", no_aw), ("PI AW", aw)]:
        print(f"{name}: peak={m['peak']:.4f} iae={m['iae']:.3f} "
              f"settling={m['settling']:.1f} final_y={m['final_y']:.4f} "
              f"KiI@cross={m['ki_i_at_crossing']} sat_time={m['sat_time']:.1f}")
    print(f"settling ratio noAW/AW={no_aw['settling'] / aw['settling']:.3f}")
    print(f"IAE ratio AW/noAW={aw['iae'] / no_aw['iae']:.3f}")
    for label, kw in [("tau5", {"tau": 5.0}), ("gain1.5", {"gain": 1.5})]:
        n = simulate(**kw)
        a = simulate(anti_windup=True, **kw)
        ratio = (a["peak"] - 1) / (n["peak"] - 1) if n["peak"] > 1 else float("nan")
        print(f"robust {label}: noAW peak={n['peak']:.4f} AW peak={a['peak']:.4f} "
              f"overshoot ratio={ratio:.3f}")
    peaks = jitter_reps()
    print(f"jitter noAW peak: mean={statistics.fmean(peaks):.4f} "
          f"median={statistics.median(peaks):.4f} "
          f"mean/median={statistics.fmean(peaks) / statistics.median(peaks):.4f} "
          f"sd={statistics.pstdev(peaks):.4f} max={max(peaks):.4f}")
    peaks_aw = jitter_reps(anti_windup=True)
    print(f"jitter AW peak: mean={statistics.fmean(peaks_aw):.4f} "
          f"median={statistics.median(peaks_aw):.4f} "
          f"sd={statistics.pstdev(peaks_aw):.4f} max={max(peaks_aw):.4f}")


if __name__ == "__main__":
    main()
