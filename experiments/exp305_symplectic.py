#!/usr/bin/env python3
"""Exp305: symplectic (Verlet) vs RK4/midpoint/Euler long-time energy.

Harmonic oscillator x''=-x, E0=0.5. Structure vs order: Verlet (2nd,
symplectic) has a shadow invariant; RK4 (4th) drifts secularly;
midpoint (2nd, non-symplectic) grows. Kepler e=0.6 robustness.
"""
import math, sys

def step(method, x, v, h):
    if method == "euler":
        return x + h*v, v - h*x
    if method == "midpoint":
        xm, vm = x + 0.5*h*v, v - 0.5*h*x
        return x + h*vm, v - h*xm
    if method == "verlet":
        vh = v - 0.5*h*x
        xn = x + h*vh
        return xn, vh - 0.5*h*xn
    if method == "rk4":
        def f(x, v): return v, -x
        k1x, k1v = f(x, v)
        k2x, k2v = f(x+0.5*h*k1x, v+0.5*h*k1v)
        k3x, k3v = f(x+0.5*h*k2x, v+0.5*h*k2v)
        k4x, k4v = f(x+h*k3x, v+h*k3v)
        return (x + h*(k1x+2*k2x+2*k3x+k4x)/6,
                v + h*(k1v+2*k2v+2*k3v+k4v)/6)
    raise ValueError(method)

def run_harmonic(method, h, T, cross_level=None):
    x, v = 1.0, 0.0
    n = int(round(T/h))
    emin = emax = 1.0
    phase = 0.0; prev = 0.0
    cross_t = None
    for i in range(1, n+1):
        x, v = step(method, x, v, h)
        er = x*x + v*v  # E/E0 since E0=0.5
        emin = min(emin, er); emax = max(emax, er)
        ang = math.atan2(-v, x)
        d = ang - prev
        while d > math.pi: d -= 2*math.pi
        while d < -math.pi: d += 2*math.pi
        phase += d; prev = ang
        if cross_level is not None and cross_t is None \
                and abs(er-1.0) > cross_level:
            cross_t = i*h
    t_end = n*h
    return dict(emin=emin, emax=emax, efinal=x*x+v*v,
                phase_err_rate=(phase-t_end)/t_end, cross_t=cross_t)

def kepler(method, h, periods):
    # a=1, e=0.6, perihelion start: r=0.4, v=2; E=-0.5, L=0.8
    px, py, vx, vy = 0.4, 0.0, 0.0, 2.0
    T = periods*2*math.pi
    n = int(round(T/h))
    def acc(px, py):
        r3 = (px*px+py*py)**1.5
        return -px/r3, -py/r3
    emin = emax = -0.5; lmax_dev = 0.0
    esum_first = esum_last = 0.0; cnt_first = cnt_last = 0
    for i in range(1, n+1):
        if method == "verlet":
            ax, ay = acc(px, py)
            vx += 0.5*h*ax; vy += 0.5*h*ay
            px += h*vx; py += h*vy
            ax, ay = acc(px, py)
            vx += 0.5*h*ax; vy += 0.5*h*ay
        else:  # rk4 on state
            def f(s):
                ax, ay = acc(s[0], s[1])
                return (s[2], s[3], ax, ay)
            s = (px, py, vx, vy)
            k1 = f(s)
            k2 = f(tuple(s[j]+0.5*h*k1[j] for j in range(4)))
            k3 = f(tuple(s[j]+0.5*h*k2[j] for j in range(4)))
            k4 = f(tuple(s[j]+h*k3[j] for j in range(4)))
            px, py, vx, vy = tuple(
                s[j] + h*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6 for j in range(4))
        r = math.hypot(px, py)
        energy = 0.5*(vx*vx+vy*vy) - 1.0/r
        emin = min(emin, energy); emax = max(emax, energy)
        lmax_dev = max(lmax_dev, abs(px*vy-py*vx-0.8)/0.8)
        frac = i/n
        if frac <= 0.1: esum_first += energy; cnt_first += 1
        if frac > 0.9: esum_last += energy; cnt_last += 1
    return dict(emin=emin, emax=emax, lmax_rel_dev=lmax_dev,
                e_first=esum_first/cnt_first, e_last=esum_last/cnt_last)

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    for method in ["verlet", "rk4", "midpoint", "euler"]:
        r = run_harmonic(method, 0.5, 10000*scale, cross_level=0.0625)
        print(f"harmonic h=0.5 T={10000*scale:g} {method}: "
              f"E/E0 min={r['emin']:.6f} max={r['emax']:.6f} "
              f"final={r['efinal']:.6g} "
              f"phase_err_rate={r['phase_err_rate']:.6f} "
              f"cross_t(0.0625)={r['cross_t']}")
    for method in ["midpoint", "euler"]:
        r = run_harmonic(method, 0.5, 100)
        print(f"harmonic h=0.5 T=100 {method}: E/E0 final={r['efinal']:.6g}")
    r = run_harmonic("verlet", 0.5, 1000)
    print(f"verlet h=0.5 T=1000 phase_err_rate={r['phase_err_rate']:.6f} "
          f"phase_err_total={r['phase_err_rate']*1000:.3f}")
    r = run_harmonic("verlet", 1.9, 1000*scale)
    print(f"verlet h=1.9 T={1000*scale:g}: E/E0 min={r['emin']:.6f} "
          f"max={r['emax']:.6f} final={r['efinal']:.6f}")
    r = run_harmonic("rk4", 0.2, 10000*scale)
    print(f"rk4 h=0.2 T={10000*scale:g}: E/E0 final={r['efinal']:.6f} "
          f"phase_err_rate={r['phase_err_rate']:.7f}")
    for method in ["verlet", "rk4"]:
        r = kepler(method, 0.05, 100*scale)
        print(f"kepler e=0.6 h=0.05 periods={100*scale:g} {method}: "
              f"E min={r['emin']:.6f} max={r['emax']:.6f} "
              f"Emean_first10%={r['e_first']:.6f} last10%={r['e_last']:.6f} "
              f"L_max_rel_dev={r['lmax_rel_dev']:.3g}")

if __name__ == "__main__":
    main()
