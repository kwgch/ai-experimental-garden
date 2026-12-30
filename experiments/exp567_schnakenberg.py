#!/usr/bin/env python3
"""exp567: Schnakenberg reaction-diffusion, Turing pattern selection.

u_t = a - u + u^2 v + Du lap u ; v_t = b - u^2 v + Dv lap v
a=0.1, b=0.9 -> steady (1, 0.9), J=[[0.8,1],[-1.8,-1]].
Linear dispersion: eigenvalues of J - k^2 diag(Du,Dv).
Critical ratio dc solves (0.8 d - 1)^2 - 4 d = 0 -> d=8.5676 (Du=1).
Alternative mechanism: d=5 < dc, pattern must decay.
Robustness: coarser grid dx=0.5 and a second noise seed.
"""
import math
import numpy as np

A, B = 0.1, 0.9
U0, V0 = A + B, B / (A + B) ** 2
J = np.array([[0.8, 1.0], [-1.8, -1.0]])


def lam_max(d, du=1.0):
    ks = np.linspace(0.0, 2.0, 20001)
    q = ks ** 2
    tr = -0.2 - (du + d * du) * q
    det = (0.8 - du * q) * (-1.0 - d * du * q) + 1.8
    lam = (tr + np.sqrt(np.maximum(tr ** 2 - 4 * det, 0.0))) / 2
    i = int(np.argmax(lam))
    return float(ks[i]), float(lam[i])


def simulate(d, n=512, length=128.0, t_final=200.0, seed=1, noise=0.01,
             record=False):
    dx = length / n
    dt = 0.6 * dx * dx / (2.0 * max(1.0, d))  # explicit stability margin
    steps = int(round(t_final / dt))
    rng = np.random.default_rng(seed)
    u = U0 + noise * rng.standard_normal(n)
    v = V0 + noise * rng.standard_normal(n)
    rms0 = float(np.std(u))
    series = []
    rec_every = max(1, int(round(1.0 / dt)))
    for s in range(steps + 1):
        if record and s % rec_every == 0:
            series.append((s * dt, float(np.std(u))))
        if s == steps:
            break
        lap_u = (np.roll(u, 1) - 2 * u + np.roll(u, -1)) / dx ** 2
        lap_v = (np.roll(v, 1) - 2 * v + np.roll(v, -1)) / dx ** 2
        u2v = u * u * v
        u = u + dt * (A - u + u2v + lap_u)
        v = v + dt * (B - u2v + d * lap_v)
    return u, v, rms0, series, dt


def dominant_mode(u, length=128.0):
    spec = np.abs(np.fft.rfft(u - np.mean(u)))
    spec[0] = 0.0
    m = int(np.argmax(spec))
    return m, (length / m if m else float("inf"))


def peaks(u, length=128.0):
    n = len(u)
    idx = [i for i in range(n)
           if u[i] > u[i - 1] and u[i] >= u[(i + 1) % n]
           and u[i] > np.mean(u) + 0.3 * np.std(u)]
    if len(idx) < 2:
        return idx, []
    gaps = [((idx[(i + 1) % len(idx)] - idx[i]) % n) * length / n
            for i in range(len(idx))]
    return idx, gaps


def growth_slope(series, lo=0.02, hi=0.15):
    pts = [(t, math.log(r)) for t, r in series if lo <= r <= hi]
    if len(pts) < 3:
        pts = [(t, math.log(r)) for t, r in series if r > 0][:10]
    t = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    slope = float(np.polyfit(t, y, 1)[0])
    return slope, pts[0][0], pts[-1][0], len(pts)


def main():
    for d in (5.0, 20.0):
        k, lam = lam_max(d)
        print(f"linear d={d}: k*={k:.4f} lam_max={lam:.4f} "
              f"wavelength={2*math.pi/k if k else float('inf'):.2f}")
    u, v, rms0, series, dt = simulate(20.0, record=True)
    m, wl = dominant_mode(u)
    idx, gaps = peaks(u)
    slope, t0, t1, npts = growth_slope(series)
    print(f"main d=20 dt={dt:.5f} rms0={rms0:.4f} rms_final={np.std(u):.4f} "
          f"u_min={u.min():.3f} u_max={u.max():.3f} amp={u.max()-u.min():.3f} "
          f"mean_u={np.mean(u):.3f} mean_v={np.mean(v):.3f}")
    print(f"main dominant m={m} wavelength={wl:.2f} peaks={len(idx)} "
          f"gap_mean={np.mean(gaps):.2f} gap_median={np.median(gaps):.2f} "
          f"gap_ratio={np.mean(gaps)/np.median(gaps):.3f} gaps="
          + ",".join(f"{g:.1f}" for g in gaps))
    print(f"main growth slope={slope:.4f} window t=[{t0:.0f},{t1:.0f}] n={npts}")
    print("rms series " + " ".join(f"{t:.0f}:{r:.3f}" for t, r in series[::5]))
    # alternative mechanism d=5
    u5, _, rms05, _, _ = simulate(5.0, t_final=100.0)
    print(f"alt d=5 rms0={rms05:.4f} rms_final={np.std(u5):.6f} "
          f"ratio={np.std(u5)/rms05:.4f} amp={u5.max()-u5.min():.4f}")
    # robustness: coarse grid, second seed
    uc, _, _, _, _ = simulate(20.0, n=256)
    mc, wlc = dominant_mode(uc)
    print(f"robust coarse dx=0.5 m={mc} wavelength={wlc:.2f} "
          f"amp={uc.max()-uc.min():.3f} rms={np.std(uc):.4f}")
    u2, _, _, _, _ = simulate(20.0, seed=2)
    m2, wl2 = dominant_mode(u2)
    print(f"robust seed2 m={m2} wavelength={wl2:.2f} "
          f"amp={u2.max()-u2.min():.3f} rms={np.std(u2):.4f}")


if __name__ == "__main__":
    main()
