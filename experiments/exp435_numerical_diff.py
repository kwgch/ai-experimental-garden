"""exp435: numerical differentiation step-size optima.
f(x)=exp(sin x), x=1. Exact f' = f*cos(1). Sweep h log grid."""
import math, random, struct, statistics

X = 1.0
def f(x): return math.exp(math.sin(x))
EXACT = f(X) * math.cos(X)
FPP = f(X) * (math.cos(X)**2 - math.sin(X))

def sweep(fn, hs):
    best = min(((abs(fn(h) - EXACT), h) for h in hs))
    return best  # (err, h)

def main():
    hs = [10**(-k/4) for k in range(0, 65)]  # 1 .. 1e-16
    fwd = sweep(lambda h: (f(X+h)-f(X))/h, hs)
    cen = sweep(lambda h: (f(X+h)-f(X-h))/(2*h), hs)
    five = sweep(lambda h: (-f(X+2*h)+8*f(X+h)-8*f(X-h)+f(X-2*h))/(12*h), hs)
    def rich(h):
        d = lambda t: (f(X+t)-f(X-t))/(2*t)
        return (4*d(h/2)-d(h))/3
    ric = sweep(rich, hs)
    print(f"fwd err={fwd[0]:.3e} h={fwd[1]:.3e}")
    print(f"central err={cen[0]:.3e} h={cen[1]:.3e}")
    print(f"five err={five[0]:.3e} h={five[1]:.3e} ratio_cen={five[0]/cen[0]:.4f}")
    print(f"richardson err={ric[0]:.3e} h={ric[1]:.3e} ratio_five={ric[0]/five[0]:.3f}")
    for h in (1e-5, 1e-8, 1e-12, 1e-20):
        cs = complex_step(h)
        print(f"complex h={h:.0e} err={abs(cs-EXACT):.3e}")
    # second derivative
    best2 = min(((abs((f(X+h)-2*f(X)+f(X-h))/h**2 - FPP), h) for h in hs))
    print(f"second err={best2[0]:.3e} h={best2[1]:.3e} ratio_cen={best2[0]/cen[0]:.1f}")
    # noisy f, sigma=1e-8, RMS over reps
    rng = random.Random(435)
    sig = 1e-8
    for h in (7.25e-6, 1e-4, 5e-4, 1e-3, 1.95e-3, 4e-3, 1e-2):
        errs = []
        for _ in range(400):
            d = ((f(X+h)+rng.gauss(0,sig)) - (f(X-h)+rng.gauss(0,sig)))/(2*h)
            errs.append(d-EXACT)
        rms = math.sqrt(statistics.mean(e*e for e in errs))
        print(f"noisy h={h:.3e} rms={rms:.3e}")
    # kink
    g = abs
    h = 1e-6
    print(f"kink central={(g(h)-g(-h))/(2*h):.3e} fwd={(g(h)-g(0))/h:.3f} bwd={(g(0)-g(-h))/h:.3f}")
    # float32
    def f32(v): return struct.unpack('f', struct.pack('f', v))[0]
    def cen32(h):
        return (f32(f(f32(X+h))) - f32(f(f32(X-h)))) / (2*h)
    b32 = sweep(cen32, [10**(-k/4) for k in range(0, 33)])
    print(f"float32 central err={b32[0]:.3e} h={b32[1]:.3e}")

def complex_step(h):
    import cmath
    return cmath.exp(cmath.sin(complex(X, h))).imag / h

if __name__ == "__main__":
    main()
