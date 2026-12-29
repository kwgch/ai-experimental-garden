"""exp440 follow-up (Uncertainty439): does initial subdivision / tanh-sinh
cure adaptive Simpson's blindness to spikes and aliasing?"""
import math, os, random, statistics
SCALE = float(os.environ.get("SCALE", "1"))

def adaptive_simpson(f, a, b, tol=1e-9, maxdepth=20):
    n = [0]
    def F(x):
        n[0] += 1; return f(x)
    def simp(a, b, fa, fb, fm):
        return (b - a) / 6 * (fa + 4 * fm + fb)
    def rec(a, b, fa, fb, fm, S, tol, depth):
        m = (a + b) / 2; lm = (a + m) / 2; rm = (m + b) / 2
        flm, frm = F(lm), F(rm)
        Sl = simp(a, m, fa, fm, flm); Sr = simp(m, b, fm, fb, frm)
        err = abs(Sl + Sr - S) / 15
        if depth <= 0 or err < tol:
            return Sl + Sr + (Sl + Sr - S) / 15, err
        l, el = rec(a, m, fa, fm, flm, Sl, tol / 2, depth - 1)
        r, er = rec(m, b, fm, fb, frm, Sr, tol / 2, depth - 1)
        return l + r, el + er
    fa, fb, fm = F(a), F(b), F((a + b) / 2)
    v, e = rec(a, b, fa, fb, fm, simp(a, b, fa, fb, fm), tol, maxdepth)
    return v, e, n[0]

def panels(f, K, tol=1e-9):
    tot = err = 0.0; n = 0
    for i in range(K):
        v, e, c = adaptive_simpson(f, i / K, (i + 1) / K, tol / K)
        tot += v; err += e; n += c
    return tot, err, n

def tanh_sinh(f, level):
    h = 0.5 ** level; tot = 0.0; n = 0; k = 0
    while k * h <= 4:
        for sgn in ([0] if k == 0 else [1, -1]):
            t = sgn * k * h
            u = math.pi / 2 * math.sinh(t)
            x = (1 + math.tanh(u)) / 2
            dx = (math.pi / 4) * math.cosh(t) / (math.cosh(u) ** 2)
            if 0 < x < 1:
                tot += f(x) * dx; n += 1
        k += 1
    return tot * h, n

def spike_found(sigma, method, reps, seed0=5000):
    found = 0; evals = []
    for s in range(reps):
        rng = random.Random(seed0 + s); c = rng.uniform(0.05, 0.95)
        f = lambda x, c=c: math.exp(-((x - c) ** 2) / (2 * sigma * sigma)) / (sigma * math.sqrt(2 * math.pi))
        if method[0] == "K":
            v, e, n = panels(f, method[1])
        else:
            v, n = tanh_sinh(f, method[1])
        evals.append(n); found += v > 0.5
    evals.sort()
    return found / reps, evals[len(evals) // 2], statistics.mean(evals)

def main():
    reps = max(40, int(400 * SCALE))
    for sigma, K in [(0.001, 16), (0.001, 64), (0.002, 8), (0.002, 2), (0.002, 1)]:
        r, med, mean = spike_found(sigma, ("K", K), reps)
        print(f"spike sigma={sigma} K={K} reps={reps} found={r:.3f} eval_med={med} eval_mean={mean:.0f}")
    for sigma, level in [(0.002, 5), (0.002, 6), (0.002, 7), (0.001, 7)]:
        r, med, mean = spike_found(sigma, ("TS", level), reps)
        print(f"spike sigma={sigma} tanh-sinh level={level} reps={reps} found={r:.3f} evals={med}")
    # alias
    f = lambda x: math.sin(2 * math.pi * 128 * x + 0.37) ** 2
    for K in [32, 6]:
        v, e, n = panels(f, K)
        print(f"alias panels K={K} value={v:.6f} err_est={e:.3g} evals={n} true=0.5")
    for level in [6, 7]:
        v, n = tanh_sinh(f, level)
        print(f"alias tanh-sinh level={level} value={v:.6f} evals={n} true=0.5")
    # endpoint singularity
    g = math.sqrt
    for level in [2, 3]:
        v, n = tanh_sinh(g, level)
        print(f"sqrt tanh-sinh level={level} err={abs(v - 2/3):.3g} evals={n}")
    v, e, n = adaptive_simpson(g, 0, 1, 1e-10)
    print(f"sqrt adaptive tol1e-10 err={abs(v - 2/3):.3g} err_est={e:.3g} evals={n}")
    # Lorentzian robustness
    eps = 1e-4; found = 0; evals = []
    for s in range(reps):
        rng = random.Random(9000 + s); c = rng.uniform(0.05, 0.95)
        f = lambda x, c=c: (eps / math.pi) / ((x - c) ** 2 + eps * eps)
        v, e, n = panels(f, 1)
        evals.append(n); found += v > 0.5
    evals.sort()
    print(f"lorentzian eps={eps} K=1 reps={reps} found={found/reps:.3f} "
          f"eval_med={evals[reps//2]} eval_mean={statistics.mean(evals):.0f}")

if __name__ == "__main__":
    main()
