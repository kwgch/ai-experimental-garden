#!/usr/bin/env python3
"""Allee (bistable Nagumo) pushed front vs Fisher-KPP pulled front.

u_t = u_xx + u(1-u)(u-a). Exact traveling wave
u(z) = 1/(1+exp(z/sqrt(2))), z = x - c t, c = (1-2a)/sqrt(2).
Pushed: exponential convergence, no Bramson log shift.
Width m(0.1)-m(0.9) = 2 sqrt(2) ln 9, profile symmetric about theta=0.5.
"""
import math
import numpy as np


def front_pos(x, u, theta):
    idx = np.nonzero(u >= theta)[0]
    if len(idx) == 0 or idx[-1] >= len(u) - 1:
        return float("nan")
    i = idx[-1]
    u0, u1 = u[i], u[i + 1]
    if u0 == u1:
        return float(x[i])
    return float(x[i] + (theta - u0) * (x[i + 1] - x[i]) / (u1 - u0))


def exact_speed(a):
    return (1.0 - 2.0 * a) / math.sqrt(2.0)


def exact_width():
    return 2.0 * math.sqrt(2.0) * math.log(9.0)


def simulate(a, dx=0.2, dt=0.01, t_end=200.0):
    x = np.arange(-80.0, 400.0 + dx, dx)
    u = (x < 0).astype(float)
    times, m05, m01, m09 = [], [], [], []
    steps = int(round(t_end / dt))
    rec_every = int(round(10.0 / dt))
    r = dt / dx ** 2
    def rhs(u):
        lap = np.empty_like(u)
        lap[1:-1] = u[:-2] - 2 * u[1:-1] + u[2:]
        lap[0] = 0.0
        lap[-1] = u[-2] - u[-1]
        return lap / dx ** 2 + u * (1.0 - u) * (u - a)
    for s in range(1, steps + 1):
        k1 = rhs(u); k2 = rhs(u + dt / 2 * k1)
        k3 = rhs(u + dt / 2 * k2); k4 = rhs(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if s % rec_every == 0:
            times.append(s * dt)
            m05.append(front_pos(x, u, 0.5))
            m01.append(front_pos(x, u, 0.1))
            m09.append(front_pos(x, u, 0.9))
    return np.array(times), np.array(m05), np.array(m01), np.array(m09)


def main():
    for a in (0.1, 0.25, 0.4, 0.6):
        t, m, m01, m09 = simulate(a)
        i100 = int(np.argmin(np.abs(t - 100)))
        speed = (m[-1] - m[i100]) / (t[-1] - t[i100])
        # log-shift slope: m(t) - c_exact t vs ln t, t>=50
        sel = t >= 50
        A = np.column_stack([np.ones(sel.sum()), np.log(t[sel])])
        coef, *_ = np.linalg.lstsq(
            A, m[sel] - exact_speed(a) * t[sel], rcond=None)
        width = m01[-1] - m09[-1]
        asym = abs((m01[-1] - m[-1]) - (m[-1] - m09[-1]))
        print(f"a={a}: speed_fd_100_200={speed:.5f} "
              f"exact={exact_speed(a):.5f} log_slope={coef[1]:+.4f} "
              f"width_t200={width:.3f} exact_width={exact_width():.3f} "
              f"asym={asym:.4f} m200={m[-1]:.3f}")


if __name__ == "__main__":
    main()
