"""exp769: Lotka-Volterra period-amplitude, troughs, dwell, discretization drift.

dx/dt = a*x - b*x*y ; dy/dt = d*x*y - g*y.  Equilibrium (g/d, a/b),
linear period T0 = 2*pi/sqrt(a*g), conserved V = d*x - g*ln x + b*y - a*ln y.
Alternative mechanism: logistic prey.  Robustness: a,g doubled.
"""
import math

A, B, D, G = 1.0, 0.1, 0.075, 1.5


def equilibrium(a=A, b=B, d=D, g=G):
    return g / d, a / b


def linear_period(a=A, g=G):
    return 2 * math.pi / math.sqrt(a * g)


def conserved(x, y, a=A, b=B, d=D, g=G):
    return d * x - g * math.log(x) + b * y - a * math.log(y)


def deriv(x, y, a=A, b=B, d=D, g=G, K=None):
    dx = a * x - b * x * y
    if K is not None:
        dx -= a * x * x / K
    return dx, d * x * y - g * y


def rk4_step(x, y, dt, **kw):
    k1 = deriv(x, y, **kw)
    k2 = deriv(x + dt / 2 * k1[0], y + dt / 2 * k1[1], **kw)
    k3 = deriv(x + dt / 2 * k2[0], y + dt / 2 * k2[1], **kw)
    k4 = deriv(x + dt * k3[0], y + dt * k3[1], **kw)
    return (x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            y + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


def integrate(x0, y0, t_end, dt=0.001, **kw):
    """Return (ts, xs, ys) sampled every step."""
    n = int(round(t_end / dt))
    ts, xs, ys = [0.0], [x0], [y0]
    x, y = x0, y0
    for i in range(n):
        x, y = rk4_step(x, y, dt, **kw)
        ts.append((i + 1) * dt)
        xs.append(x)
        ys.append(y)
    return ts, xs, ys


def peak_times(ts, vs):
    """Local maxima times (parabolic interpolation)."""
    out = []
    for i in range(1, len(vs) - 1):
        if vs[i - 1] < vs[i] >= vs[i + 1]:
            denom = vs[i - 1] - 2 * vs[i] + vs[i + 1]
            shift = 0.5 * (vs[i - 1] - vs[i + 1]) / denom if denom else 0.0
            out.append(ts[i] + shift * (ts[i + 1] - ts[i]))
    return out


def orbit(f, a=A, b=B, d=D, g=G, periods=3):
    xs_eq, ys_eq = equilibrium(a, b, d, g)
    t_end = periods * 3 * linear_period(a, g)
    return integrate(f * xs_eq, ys_eq, t_end, a=a, b=b, d=d, g=g)


def period_of(f, **kw):
    ts, xs, ys = orbit(f, **kw)
    pk = peak_times(ts, xs)
    diffs = [pk[i + 1] - pk[i] for i in range(len(pk) - 1)]
    return sum(diffs) / len(diffs)


def time_stats(f):
    """Over one full period (peak to peak): mean/median of x, dwell x<2,
    troughs, predator-peak lag fraction."""
    ts, xs, ys = orbit(f)
    pk = peak_times(ts, xs)
    t0, t1 = pk[0], pk[1]
    seg = [(t, x, y) for t, x, y in zip(ts, xs, ys) if t0 <= t < t1]
    sx = sorted(x for _, x, _ in seg)
    m = len(sx)
    median = sx[m // 2] if m % 2 else 0.5 * (sx[m // 2 - 1] + sx[m // 2])
    ypk = [t for t in peak_times(ts, ys) if t0 < t < t1]
    return {
        "period": t1 - t0,
        "x_mean": sum(sx) / m,
        "x_median": median,
        "dwell_x_lt_2": sum(1 for x in sx if x < 2) / m,
        "x_min": sx[0],
        "y_min": min(y for _, _, y in seg),
        "lag_frac": (ypk[0] - t0) / (t1 - t0) if ypk else None,
    }


def euler_drift(dt, f=2.0):
    """V change over one nominal period T0 under explicit Euler."""
    xs_eq, ys_eq = equilibrium()
    x, y = f * xs_eq, ys_eq
    v0 = conserved(x, y)
    n = int(round(linear_period() / dt))
    for _ in range(n):
        dx, dy = deriv(x, y)
        x, y = x + dt * dx, y + dt * dy
    return conserved(x, y) - v0


def rk4_drift(dt, f=2.0):
    xs_eq, ys_eq = equilibrium()
    x, y = f * xs_eq, ys_eq
    v0 = conserved(x, y)
    n = int(round(linear_period() / dt))
    for _ in range(n):
        x, y = rk4_step(x, y, dt)
    return conserved(x, y) - v0


def logistic_decay(K=40.0):
    """Peak excess ratio per period, logistic prey, start (24,5)."""
    ts, xs, ys = integrate(24.0, 5.0, 40.0, K=K)
    pk = peak_times(ts, xs)
    peaks = []
    for t in pk:
        i = min(range(len(ts)), key=lambda j: abs(ts[j] - t))
        peaks.append(xs[i])
    excess = [p - 20.0 for p in peaks]
    ratios = [excess[i + 1] / excess[i] for i in range(len(excess) - 1)
              if excess[i] > 0.01]
    return peaks, ratios


def main():
    xs_eq, ys_eq = equilibrium()
    t0 = linear_period()
    print(f"equilibrium=({xs_eq},{ys_eq}) T0={t0:.6f}")
    for f in (1.05, 1.5, 2.0, 4.0, 8.0):
        st = time_stats(f)
        print(f"f={f}: period={st['period']:.4f} ratio={st['period']/t0:.4f} "
              f"x_mean={st['x_mean']:.3f} x_median={st['x_median']:.3f} "
              f"dwell_x<2={st['dwell_x_lt_2']:.4f} x_min={st['x_min']:.4f} "
              f"y_min={st['y_min']:.4f} lag_frac={st['lag_frac']:.4f}")
    for dt in (0.02, 0.01, 0.005):
        print(f"euler dt={dt}: V drift/T0={euler_drift(dt):.6f}")
    print(f"euler drift ratio dt0.02/0.01={euler_drift(0.02)/euler_drift(0.01):.3f}")
    print(f"rk4 dt=0.05: V drift/T0={rk4_drift(0.05):.3e}")
    peaks, ratios = logistic_decay()
    print(f"logistic K=40 peaks={[round(p,3) for p in peaks]} "
          f"decay ratios={[round(r,4) for r in ratios]}")
    p_base = period_of(4.0)
    p_double = period_of(4.0, a=2.0, g=3.0)
    print(f"robustness f=4 period ratio base={p_base/t0:.4f} "
          f"a,g doubled={p_double/linear_period(2.0,3.0):.4f}")


if __name__ == "__main__":
    main()
