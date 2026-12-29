"""exp437: adaptive Simpson blindness to undiscovered spikes / aliasing."""
import math, random, statistics, os
SCALE = float(os.environ.get("SCALE", "1"))

def adapt(f, a=0.0, b=1.0, tol=1e-9, maxdepth=25, mindepth=0):
    evals = 0
    def F(x):
        nonlocal evals; evals += 1; return f(x)
    fa, fb = F(a), F(b); m = (a + b) / 2; fm = F(m)
    S = (b - a) / 6 * (fa + 4 * fm + fb)
    def rec(a, b, fa, fm, fb, S, tol, depth, forced):
        m = (a + b) / 2; lm = (a + m) / 2; rm = (m + b) / 2
        flm, frm = F(lm), F(rm)
        Sl = (m - a) / 6 * (fa + 4 * flm + fm)
        Sr = (b - m) / 6 * (fm + 4 * frm + fb)
        err = abs(Sl + Sr - S) / 15
        if depth <= 0 or (forced <= 0 and err <= tol):
            return Sl + Sr + (Sl + Sr - S) / 15, err
        l, el = rec(a, m, fa, flm, fm, Sl, tol / 2, depth - 1, forced - 1)
        r, er = rec(m, b, fm, frm, fb, Sr, tol / 2, depth - 1, forced - 1)
        return l + r, el + er
    val, err = rec(a, b, fa, fm, fb, S, tol, maxdepth, mindepth)
    return val, err, evals

def spike(sigma, x0):
    return lambda x: math.exp(-((x - x0) / sigma) ** 2)

def main():
    reps = max(20, int(400 * SCALE))
    # Q1 random position discovery
    for sigma in [0.02, 0.0075, 0.002]:
        rng = random.Random(437)
        ratios, evals = [], []
        for _ in range(reps):
            x0 = rng.random()
            v, e, n = adapt(spike(sigma, x0))
            ratios.append(v / (sigma * math.sqrt(math.pi))); evals.append(n)
        print(f"Q1 sigma={sigma} reps={reps} disc={sum(r>0.5 for r in ratios)/reps:.3f} "
              f"meanratio={statistics.mean(ratios):.3f} medratio={statistics.median(ratios):.4f} "
              f"medeval={statistics.median(evals):.0f} meaneval={statistics.mean(evals):.1f}")
    # Q2 background
    sigma, x0 = 0.001, 0.3713; true_spike = sigma * math.sqrt(math.pi)
    for name, bg, bgtrue in [("const1", lambda x: 1.0, 1.0), ("exp", math.exp, math.e - 1),
                             ("sin20", lambda x: math.sin(20 * x), (1 - math.cos(20)) / 20)]:
        f = lambda x, bg=bg: bg(x) + spike(sigma, x0)(x)
        v, e, n = adapt(f)
        print(f"Q2 bg={name} err={v-(bgtrue+true_spike):.4g} est={e:.3g} evals={n}")
    # Q3 aliasing oscillation
    for k, phi in [(128, 0.37), (128, 0.0), (37, 0.2), (100, 0.1)]:
        f = lambda x, k=k, p=phi: math.sin(2 * math.pi * k * x + p) ** 2
        v, e, n = adapt(f)
        print(f"Q3 k={k} phi={phi} val={v:.6f} true=0.5 sin2phi={math.sin(phi)**2:.6f} est={e:.3g} evals={n}")
    # Q4 forced mindepth
    for md in [0, 4, 6, 8]:
        rng = random.Random(438); ratios, evals = [], []
        r2 = max(20, int(200 * SCALE))
        for _ in range(r2):
            x0 = rng.random()
            v, e, n = adapt(spike(0.001, x0), mindepth=md)
            ratios.append(v / true_spike); evals.append(n)
        print(f"Q4 mindepth={md} reps={r2} disc={sum(r>0.5 for r in ratios)/r2:.3f} "
              f"meanratio={statistics.mean(ratios):.3f} medeval={statistics.median(evals):.0f}")
    # Q5 Lorentzian heavy tail
    for eps in [1e-3, 3e-5, 1e-5]:
        f = lambda x, eps=eps: eps / ((x - x0) ** 2 + eps ** 2)
        true = math.atan((1 - x0) / eps) - math.atan(-x0 / eps)
        v, e, n = adapt(f)
        print(f"Q5 lor eps={eps:g} err={v-true:.4g} est={e:.3g} evals={n}")
    # Q6 sqrt endpoint singularity
    for tol in [1e-6, 1e-9, 1e-12]:
        v, e, n = adapt(math.sqrt, tol=tol)
        print(f"Q6 sqrt tol={tol:g} err={abs(v-2/3):.4g} est={e:.3g} evals={n}")
    # Q7 fixed composite Simpson vs adaptive, random spike
    for N in [256, 1024, 4096]:
        rng = random.Random(439); ratios = []
        r3 = max(20, int(200 * SCALE))
        for _ in range(r3):
            xx = rng.random(); f = spike(0.001, xx); h = 1.0 / N
            s = f(0) + f(1) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, N))
            ratios.append(s * h / 3 / true_spike)
        print(f"Q7 fixed N={N} reps={r3} meanratio={statistics.mean(ratios):.3f} "
              f"medratio={statistics.median(ratios):.3f} disc={sum(r>0.5 for r in ratios)/r3:.3f}")
    # Q8 kink
    for tol in [1e-6, 1e-9, 1e-12]:
        v, e, n = adapt(lambda x: abs(x - x0), tol=tol)
        true = x0 ** 2 / 2 + (1 - x0) ** 2 / 2
        print(f"Q8 kink tol={tol:g} err={abs(v-true):.4g} est={e:.3g} evals={n}")
    # robustness: spike at midpoint (initial sample) vs quarter point
    for xx in [0.5, 0.375, 0.25]:
        v, e, n = adapt(spike(0.001, xx))
        print(f"R spike x0={xx} ratio={v/true_spike:.4f} est={e:.3g} evals={n}")

if __name__ == "__main__":
    main()
