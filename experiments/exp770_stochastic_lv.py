"""exp770 follow-up: stochastic Lotka-Volterra (Gillespie) extinction vs scale
Omega, and log-coordinate Euler drift vs original-coordinate Euler.

Reactions (X prey, Y predator, scale Omega):
  prey birth      rate a*X            X+1
  predation death rate b*X*Y/Omega    X-1
  predator birth  rate d*X*Y/Omega    Y+1
  predator death  rate g*Y            Y-1
Deterministic limit matches exp769 with x=X/Omega, y=Y/Omega.
"""
import math
import random

A, B, D, G = 1.0, 0.1, 0.075, 1.5


def conserved(x, y):
    return D * x - G * math.log(x) + B * y - A * math.log(y)


def euler_drift(dt, f=2.0):
    x, y = f * 20.0, 10.0
    v0 = conserved(x, y)
    n = int(round(2 * math.pi / math.sqrt(A * G) / dt))
    for _ in range(n):
        dx, dy = A * x - B * x * y, D * x * y - G * y
        x, y = x + dt * dx, y + dt * dy
    return conserved(x, y) - v0


def log_euler_drift(dt, f=2.0):
    """Euler in u=ln x, v=ln y: du/dt=a-b*e^v, dv/dt=d*e^u-g (Hamiltonian)."""
    u, v = math.log(f * 20.0), math.log(10.0)
    v0 = conserved(math.exp(u), math.exp(v))
    n = int(round(2 * math.pi / math.sqrt(A * G) / dt))
    for _ in range(n):
        du, dv = A - B * math.exp(v), D * math.exp(u) - G
        u, v = u + dt * du, v + dt * dv
    return conserved(math.exp(u), math.exp(v)) - v0


def gillespie_one(omega, f, t_max, rng):
    """Return (extinct_species or None, t_extinct or t_max, time_avg_x,
    peak_interval_mean or None)."""
    X = int(round(f * 20 * omega))
    Y = int(round(10 * omega))
    t = 0.0
    area = 0.0  # integral of X dt
    # sample X on a fixed grid for smoothed peak detection
    grid_dt = 0.05
    samples = [X]
    next_sample = grid_dt
    while t < t_max:
        r1 = A * X
        r2 = B * X * Y / omega
        r3 = D * X * Y / omega
        r4 = G * Y
        total = r1 + r2 + r3 + r4
        dt = -math.log(1.0 - rng.random()) / total
        if t + dt > t_max:
            area += X * (t_max - t)
            t = t_max
            break
        area += X * dt
        t += dt
        while next_sample <= t and next_sample <= t_max:
            samples.append(X)
            next_sample += grid_dt
        u = rng.random() * total
        if u < r1:
            X += 1
        elif u < r1 + r2:
            X -= 1
        elif u < r1 + r2 + r3:
            Y += 1
        else:
            Y -= 1
        if X == 0:
            return "prey", t, area / t, None
        if Y == 0:
            return "predator", t, area / t, None
    return None, t, area / t_max, smoothed_peak_interval(samples, grid_dt)


def smoothed_peak_interval(samples, grid_dt, window=11, min_sep=60):
    """Mean interval between peaks of the moving-average series.
    min_sep in samples (60*0.05=3 time units)."""
    if len(samples) < window + 2:
        return None
    sm = [sum(samples[i:i + window]) / window
          for i in range(len(samples) - window + 1)]
    peaks = []
    for i in range(1, len(sm) - 1):
        if sm[i - 1] < sm[i] >= sm[i + 1]:
            if peaks and i - peaks[-1] < min_sep:
                if sm[i] > sm[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    if len(peaks) < 2:
        return None
    intervals = [(peaks[i + 1] - peaks[i]) * grid_dt
                 for i in range(len(peaks) - 1)]
    return sum(intervals) / len(intervals)


def extinction_stats(omega, f, t_max, reps, seed):
    rng = random.Random(seed)
    extinct = {"prey": 0, "predator": 0}
    t_ext = []
    surv_avg = []
    peak_means = []
    for _ in range(reps):
        sp, t, avg_x, peak_mean = gillespie_one(omega, f, t_max, rng)
        if sp is None:
            surv_avg.append(avg_x / omega)
            if peak_mean is not None:
                peak_means.append(peak_mean)
        else:
            extinct[sp] += 1
            t_ext.append(t)
    n_ext = extinct["prey"] + extinct["predator"]
    return {
        "omega": omega, "f": f, "reps": reps,
        "p_extinct": n_ext / reps,
        "se": math.sqrt((n_ext / reps) * (1 - n_ext / reps) / reps),
        "predator_first_share": (extinct["predator"] / n_ext) if n_ext else None,
        "t_ext_median": (sorted(t_ext)[len(t_ext) // 2] if t_ext else None),
        "surv_x_avg_mean": (sum(surv_avg) / len(surv_avg) if surv_avg else None),
        "surv_n": len(surv_avg),
        "peak_interval_mean": (sum(peak_means) / len(peak_means)
                               if peak_means else None),
    }


def main():
    for dt in (0.02, 0.01):
        e, l = euler_drift(dt), log_euler_drift(dt)
        print(f"dt={dt}: euler drift={e:.6f} log-euler drift={l:.6f} "
              f"abs ratio={abs(l)/abs(e):.4f}")
    for omega, f, t_max, reps, seed in [
            (1, 4.0, 30.0, 400, 7701),
            (1, 2.0, 60.0, 400, 7702),
            (5, 4.0, 60.0, 250, 7703),
            (20, 4.0, 60.0, 150, 7704),
            (20, 2.0, 60.0, 150, 7705)]:
        s = extinction_stats(omega, f, t_max, reps, seed)
        print(f"Omega={omega} f={f} t_max={t_max} reps={reps}: "
              f"p_extinct={s['p_extinct']:.3f} (SE {s['se']:.3f}) "
              f"predator_first={s['predator_first_share']} "
              f"t_ext_median={s['t_ext_median']} surv_n={s['surv_n']} "
              f"surv_x_avg={s['surv_x_avg_mean']} "
              f"peak_interval={s['peak_interval_mean']}")


if __name__ == "__main__":
    main()
