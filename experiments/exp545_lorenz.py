#!/usr/bin/env python3
"""Lorenz: Lyapunov exponent, KY dimension, lobe residence hazard."""
import math, statistics

SIGMA, BETA = 10.0, 8.0 / 3.0

def deriv(s, rho):
    x, y, z = s
    return (SIGMA * (y - x), x * (rho - z) - y, x * y - BETA * z)

def rk4(s, dt, rho):
    k1 = deriv(s, rho)
    k2 = deriv(tuple(s[i] + dt / 2 * k1[i] for i in range(3)), rho)
    k3 = deriv(tuple(s[i] + dt / 2 * k2[i] for i in range(3)), rho)
    k4 = deriv(tuple(s[i] + dt * k3[i] for i in range(3)), rho)
    return tuple(s[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(3))

def fixed_points(rho):
    c = math.sqrt(BETA * (rho - 1))
    return (c, c, rho - 1), (-c, -c, rho - 1)

def hopf_rho():
    return SIGMA * (SIGMA + BETA + 3) / (SIGMA - BETA - 1)

def ky_dimension(lam1):
    lam3 = -(SIGMA + BETA + 1) - lam1  # lam2 = 0 along flow
    return 2 + lam1 / abs(lam3)

def benettin(rho=28.0, T=2000.0, dt=0.005, s0=(1.0, 1.0, 20.0)):
    s = s0
    for _ in range(int(50 / dt)):  # transient
        s = rk4(s, dt, rho)
    d = (1e-8, 0.0, 0.0)
    total, steps = 0.0, int(T / dt)
    renorm = int(1.0 / dt)
    for i in range(steps):
        s2 = rk4(tuple(s[j] + d[j] for j in range(3)), dt, rho)
        s = rk4(s, dt, rho)
        d = tuple(s2[j] - s[j] for j in range(3))
        if (i + 1) % renorm == 0:
            n = math.sqrt(sum(v * v for v in d))
            total += math.log(n / 1e-8)
            d = tuple(v / n * 1e-8 for v in d)
    return total / T

def trajectory_stats(rho=28.0, T=2000.0, dt=0.005):
    s = (1.0, 1.0, 20.0)
    for _ in range(int(50 / dt)):
        s = rk4(s, dt, rho)
    zs, pos = [], 0
    steps = int(T / dt)
    # z maxima: dz/dt sign + to -
    prev_dz = deriv(s, rho)[2]
    maxima = []  # (z, sign of x)
    for i in range(steps):
        s = rk4(s, dt, rho)
        if i % 10 == 0:
            zs.append(s[2])
            pos += s[0] > 0
        dz = deriv(s, rho)[2]
        if prev_dz > 0 >= dz:
            maxima.append((s[2], 1 if s[0] > 0 else -1))
        prev_dz = dz
    # residence: runs of same-sign maxima
    runs, cur = [], 1
    for (_, a), (_, b) in zip(maxima, maxima[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur); cur = 1
    runs.append(cur)
    # hazard: P(run ends at k | run >= k)
    hazard = {}
    for k in range(1, 9):
        at_risk = sum(1 for r in runs if r >= k)
        if at_risk >= 20:
            hazard[k] = sum(1 for r in runs if r == k) / at_risk
    return dict(mean_z=statistics.mean(zs), sd_z=statistics.pstdev(zs),
                frac_pos=pos / len(zs), n_maxima=len(maxima),
                run_mean=statistics.mean(runs), run_median=statistics.median(runs),
                run_max=max(runs), n_runs=len(runs), hazard=hazard,
                zmax_mean=statistics.mean(z for z, _ in maxima),
                zmax_sd=statistics.pstdev([z for z, _ in maxima]))

def settle_distance(rho=24.0, T=300.0, dt=0.01):
    s = (1.0, 1.0, 20.0)
    for _ in range(int(T / dt)):
        s = rk4(s, dt, rho)
    return min(math.dist(s, fp) for fp in fixed_points(rho)), s

if __name__ == "__main__":
    lam = benettin()
    print(f"lam1={lam:.4f} DKY={ky_dimension(lam):.4f} hopf_rho={hopf_rho():.3f}")
    st = trajectory_stats()
    for k, v in st.items():
        print(k, v if not isinstance(v, float) else round(v, 4))
    d, s = settle_distance()
    print(f"rho24 settle_dist={d:.6f} final={tuple(round(v,3) for v in s)}")
    print(f"rho32 lam1={benettin(rho=32.0, T=1000.0):.4f}")
