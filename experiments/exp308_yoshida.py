"""exp308: Yoshida 4th-order symplectic vs Verlet/RK4 (Uncertainty307).
Harmonic, Kepler e=0.6, Henon-Heiles chaos, Duffing. Deterministic."""
import math, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
W1 = 1.0 / (2.0 - 2.0 ** (1/3)); W0 = -2.0 ** (1/3) * W1

def leapfrog_step(x, v, h, accel):
    v = [vi + 0.5*h*a for vi, a in zip(v, accel(x))]
    x = [xi + h*vi for xi, vi in zip(x, v)]
    v = [vi + 0.5*h*a for vi, a in zip(v, accel(x))]
    return x, v

def yoshida_step(x, v, h, accel):
    for w in (W1, W0, W1):
        x, v = leapfrog_step(x, v, w*h, accel)
    return x, v

def rk4_step(x, v, h, accel):
    def f(x, v): return v, accel(x)
    k1x, k1v = f(x, v)
    k2x, k2v = f([a+0.5*h*b for a, b in zip(x, k1x)],
                 [a+0.5*h*b for a, b in zip(v, k1v)])
    k3x, k3v = f([a+0.5*h*b for a, b in zip(x, k2x)],
                 [a+0.5*h*b for a, b in zip(v, k2v)])
    k4x, k4v = f([a+h*b for a, b in zip(x, k3x)],
                 [a+h*b for a, b in zip(v, k3v)])
    x = [a + h/6*(b+2*c+2*d+e) for a, b, c, d, e in zip(x, k1x, k2x, k3x, k4x)]
    v = [a + h/6*(b+2*c+2*d+e) for a, b, c, d, e in zip(v, k1v, k2v, k3v, k4v)]
    return x, v

STEPPERS = {"verlet": leapfrog_step, "yoshida": yoshida_step, "rk4": rk4_step}

def run(name, x, v, h, T, accel, energy):
    step = STEPPERS[name]; n = int(round(T/h)); E0 = energy(x, v)
    es = []
    for i in range(n):
        x, v = step(x, v, h, accel)
        if not all(math.isfinite(z) and abs(z) < 1e12 for z in x+v):
            return {"blow": i*h, "emin": min(es) if es else float('nan'),
                    "emax": float('inf'), "efinal": float('inf'),
                    "x": x, "v": v, "es": es}
        es.append(energy(x, v)/E0)
    k = max(1, len(es)//10)
    return {"blow": None, "emin": min(es), "emax": max(es),
            "efinal": es[-1], "width": max(es)-min(es),
            "drift": sum(es[-k:])/k - sum(es[:k])/k, "x": x, "v": v, "es": es}

def harm_accel(x): return [-x[0]]
def harm_E(x, v): return 0.5*(x[0]**2 + v[0]**2)

def main():
    T = 10000*SCALE
    for name in STEPPERS:
        r = run(name, [1.0], [0.0], 0.5, T, harm_accel, harm_E)
        # phase: x(T)=cos(T) exact; estimate phase error via atan2(-v,x)-T wrapped
        ph = math.atan2(-r["v"][0], r["x"][0])
        err = (ph - T + math.pi) % (2*math.pi) - math.pi
        # unwrap ambiguity: use short-T run for rate instead below
        print(f"harm h=0.5 {name} width={r['width']:.6g} emin={r['emin']:.6g} "
              f"emax={r['emax']:.6g} efinal={r['efinal']:.6g} drift={r['drift']:.3g}")
    # phase rate from T=200 (unwrap by tracking angle increments)
    for name in STEPPERS:
        for h in (0.5, 0.25):
            x, v = [1.0], [0.0]; step = STEPPERS[name]
            prev = 0.0; total = 0.0; TT = 200.0
            for _ in range(int(TT/h)):
                x, v = step(x, v, h, harm_accel)
                ph = math.atan2(-v[0], x[0])
                d = (ph - prev + math.pi) % (2*math.pi) - math.pi
                total += d; prev = ph
            print(f"phase {name} h={h} rate_err={(total-TT)/TT:.6g}")
    # stability
    for h in (1.1, 1.5, 1.9):
        for name in ("verlet", "yoshida"):
            r = run(name, [1.0], [0.0], h, 2000*SCALE, harm_accel, harm_E)
            print(f"stab h={h} {name} blow={r['blow']} emin={r['emin']:.6g} emax={r['emax']:.6g}")
    # equal cost
    r = run("yoshida", [1.0], [0.0], 0.75, T, harm_accel, harm_E)
    print(f"equalcost yoshida h=0.75 width={r['width']:.6g} drift={r['drift']:.3g} efinal={r['efinal']:.6g}")
    r = run("rk4", [1.0], [0.0], 1.0, T, harm_accel, harm_E)
    print(f"equalcost rk4 h=1.0 width={r['width']:.6g} efinal={r['efinal']:.6g}")
    # Kepler e=0.6, a=1, period 2pi, start apoapsis
    e = 0.6; r0 = 1+e; v0 = math.sqrt((1-e)/(1+e))
    def kep_accel(x):
        rr = (x[0]**2+x[1]**2)**1.5; return [-x[0]/rr, -x[1]/rr]
    def kep_E(x, v):
        return 0.5*(v[0]**2+v[1]**2) - 1/math.hypot(x[0], x[1])
    L0 = r0*v0; period = 2*math.pi; h = period/2000
    for name in STEPPERS:
        x, v = [r0, 0.0], [0.0, v0]; step = STEPPERS[name]
        es = []; lmax = 0.0; n = int(100*period/h*SCALE)
        for _ in range(n):
            x, v = step(x, v, h, kep_accel)
            es.append(kep_E(x, v)); lmax = max(lmax, abs(x[0]*v[1]-x[1]*v[0]-L0))
        print(f"kepler {name} Ewidth={max(es)-min(es):.6g} Ldev={lmax:.3g} "
              f"Emean_first={sum(es[:len(es)//10])/(len(es)//10):.6f} "
              f"Emean_last={sum(es[-len(es)//10:])/(len(es)//10):.6f}")
    # Henon-Heiles E0=0.125: x=0,y=0.3? choose p... standard: q=(0,0.2), solve py
    def hh_accel(q):
        x, y = q; return [-x - 2*x*y, -y - (x*x - y*y)]
    def hh_E(q, p):
        x, y = q
        return 0.5*(p[0]**2+p[1]**2) + 0.5*(x*x+y*y) + x*x*y - y**3/3
    q0 = [0.0, 0.2]; E0 = 0.125
    py = math.sqrt(2*(E0 - (0.5*0.04 - 0.008/3)))
    for name in STEPPERS:
        r = run(name, list(q0), [0.0, py], 0.2, 5000*SCALE, hh_accel, hh_E)
        dev = max(abs(e-1) for e in r["es"])*E0
        lastdev = abs(r["es"][-1]-1)*E0
        print(f"henon {name} maxEdev={dev:.6g} finalEdev={lastdev:.6g} drift_rel={r['drift']:.3g}")
    # Duffing
    def duf_accel(x): return [-x[0] - x[0]**3]
    def duf_E(x, v): return 0.5*v[0]**2 + 0.5*x[0]**2 + 0.25*x[0]**4
    for name in ("verlet", "yoshida", "rk4"):
        r = run(name, [1.5], [0.0], 0.3, 5000*SCALE, duf_accel, duf_E)
        dev = max(abs(e-1) for e in r["es"])
        print(f"duffing {name} maxEdev_rel={dev:.6g} drift_rel={r['drift']:.3g}")

if __name__ == "__main__":
    main()
