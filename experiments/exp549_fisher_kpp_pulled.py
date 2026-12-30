#!/usr/bin/env python3
"""Fisher-KPP pulled front: Bramson log shift, tail selection, D scaling.

u_t = D u_xx + u(1-u). Steep IC: m(t) = c*t - (3/(2 lam*)) ln t + const
- 3 sqrt(pi)/sqrt(t) * (x-scale) + ...  (Bramson; Ebert-van Saarloos)
Exponential tail lam<lam*: speed lam + D*lam... here D=1: lam + 1/lam.
"""
import math
import numpy as np


def front_pos(x, u, theta):
    """Rightmost crossing of u=theta, linear interpolation."""
    idx = np.nonzero(u >= theta)[0]
    if len(idx) == 0 or idx[-1] >= len(u) - 1:
        return float("nan")
    i = idx[-1]
    u0, u1 = u[i], u[i + 1]
    if u0 == u1:
        return float(x[i])
    return float(x[i] + (theta - u0) * (x[i + 1] - x[i]) / (u1 - u0))


def simulate(D=1.0, lam=None, dx=0.2, dt=0.01, t_end=300.0, x_max=900.0,
             record_from=10.0):
    x = np.arange(-50.0, x_max + dx, dx)
    if lam is None:  # steep (step) initial condition
        u = (x < 0).astype(float)
    else:
        u = np.where(x < 0, 1.0, np.exp(-lam * x))
    times, m05, m01, m09 = [], [], [], []
    steps = int(round(t_end / dt))
    rec_every = int(round(10.0 / dt))
    r = D * dt / dx ** 2
    assert r <= 0.5, "explicit stability"
    def rhs(u):
        lap = np.empty_like(u)
        lap[1:-1] = u[:-2] - 2 * u[1:-1] + u[2:]
        lap[0] = 0.0
        lap[-1] = u[-2] - u[-1]  # Neumann-ish right edge (u~0 there)
        return (D / dx ** 2) * lap + u * (1.0 - u)
    for s in range(1, steps + 1):
        k1 = rhs(u); k2 = rhs(u + dt / 2 * k1)
        k3 = rhs(u + dt / 2 * k2); k4 = rhs(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if s % rec_every == 0:
            t = s * dt
            if t >= record_from - 1e-9:
                times.append(t)
                m05.append(front_pos(x, u, 0.5))
                m01.append(front_pos(x, u, 0.1))
                m09.append(front_pos(x, u, 0.9))
    return np.array(times), np.array(m05), np.array(m01), np.array(m09)


def bramson_fit(t, m, c, t_min=50.0):
    sel = t >= t_min
    A = np.column_stack([np.ones(sel.sum()), np.log(t[sel]),
                         1.0 / np.sqrt(t[sel])])
    coef, *_ = np.linalg.lstsq(A, m[sel] - c * t[sel], rcond=None)
    resid = (m[sel] - c * t[sel]) - A @ coef
    return coef, float(np.sqrt(np.mean(resid ** 2)))


def fd_speed(t, m, t0, t1):
    i0 = int(np.argmin(np.abs(t - t0)))
    i1 = int(np.argmin(np.abs(t - t1)))
    return float((m[i1] - m[i0]) / (t[i1] - t[i0]))


def main():
    # steep IC, main grid
    t, m, m01, m09 = simulate()
    coef, rms = bramson_fit(t, m, c=2.0)
    width = m01 - m09
    i50 = int(np.argmin(np.abs(t - 50)))
    print(f"steep: bramson_a={coef[0]:.4f} b={coef[1]:.4f} "
          f"c_ebert={coef[2]:.4f} fit_rms={rms:.5f}")
    print(f"steep: speed_fd_200_300={fd_speed(t, m, 200, 300):.5f} "
          f"m300={m[-1]:.3f} m300_minus_2t={m[-1] - 600:.3f}")
    print(f"steep: width_t50={width[i50]:.3f} width_t300={width[-1]:.3f} "
          f"width_change_frac={width[-1] / width[i50] - 1:+.4f}")
    sel = t >= 50
    for label, fixed in (("c_fixed_ebert", ("c", -3 * math.sqrt(math.pi))),
                         ("b_fixed_bramson", ("b", -1.5))):
        if fixed[0] == "c":
            A = np.column_stack([np.ones(sel.sum()), np.log(t[sel])])
            y = m[sel] - 2 * t[sel] - fixed[1] / np.sqrt(t[sel])
        else:
            A = np.column_stack([np.ones(sel.sum()), 1 / np.sqrt(t[sel])])
            y = m[sel] - 2 * t[sel] - fixed[1] * np.log(t[sel])
        cf, *_ = np.linalg.lstsq(A, y, rcond=None)
        print(f"steep {label}: coef={cf} rms="
              f"{float(np.sqrt(np.mean((y - A @ cf) ** 2))):.5f}")
    A = np.column_stack([np.ones(sel.sum()), np.log(t[sel])])
    cf, *_ = np.linalg.lstsq(A, m[sel] - 2 * t[sel], rcond=None)
    print(f"steep log_only_slope={cf[1]:.4f} a={cf[0]:.4f}")
    print("steep m(t)-2t:", " ".join(
        f"{int(tt)}:{mm - 2 * tt:.2f}" for tt, mm in zip(t[::5], m[::5])))

    # exponential tails (alternative mechanism: tail-dominated selection)
    for lam in (0.5, 2.0):
        t2, m2, _, _ = simulate(lam=lam, x_max=1000.0)
        print(f"tail lam={lam}: speed_fd_200_300="
              f"{fd_speed(t2, m2, 200, 300):.5f} m300={m2[-1]:.3f}")

    # robustness: D=4 (x-scale x2, c=4, bramson slope -3)
    t3, m3, _, _ = simulate(D=4.0, dx=0.4, dt=0.01, x_max=1600.0)
    coef3, rms3 = bramson_fit(t3, m3, c=4.0)
    print(f"D4: speed_fd_200_300={fd_speed(t3, m3, 200, 300):.5f} "
          f"bramson_b={coef3[1]:.4f} c_ebert={coef3[2]:.4f} "
          f"fit_rms={rms3:.5f} m300={m3[-1]:.3f}")

    # grid refinement check (noise scale for headline): dx=0.1 to t=150
    t4, m4, _, _ = simulate(dx=0.1, dt=0.0025, t_end=150.0, x_max=500.0)
    i150 = int(np.argmin(np.abs(t - 150)))
    print(f"refine dx0.1: m150={m4[-1]:.4f} dx0.2_m150={m[i150]:.4f} "
          f"diff={m4[-1] - m[i150]:+.4f}")


if __name__ == "__main__":
    main()
