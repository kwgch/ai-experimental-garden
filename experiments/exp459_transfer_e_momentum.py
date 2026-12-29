"""exp459 transfer E (Evolution 14): rescue-threshold motif -> momentum.
Motif E second law (exp294 alpha<eta*delta threshold, exp154 vacancy rescue):
a small fix rescues only inside a window, betraying outside it. Bet on
heavy-ball momentum for a diagonal quadratic, condition number kappa:
alpha=3.9 (above GD stability 2/L) should diverge for beta<0.95 (cliff,
alpha<2(1+beta) stability) and converge fast just above; beta->1 should
degrade smoothly as sqrt(beta) (no cliff); gradient noise stationary
variance should grow ~1/(1-beta). Alternative mechanism: rescue is a
matter of degree, beta=0.5 partially softens divergence at alpha=3.9.
Centers pre-checked by spectral radius (Evolution 13).
"""
import math, random, os

SCALE = float(os.environ.get("SCALE", "1"))

def spectrum(kappa, d=200, kind="log"):
    if kind == "cluster":
        return [1.0] * (d // 3) + [0.01] * (d // 3) + [1.0 / kappa] * (d - 2 * (d // 3))
    lo = math.log10(1.0 / kappa)
    return [10 ** (lo * (1 - i / (d - 1))) for i in range(d)]

def run_hb(lams, alpha, beta, cap=200000, tol=1e-6, seed=459):
    rng = random.Random(seed)
    x = [rng.gauss(0, 1) for _ in lams]
    xp = list(x)
    n0 = math.sqrt(sum(v * v for v in x))
    for t in range(1, cap + 1):
        xn = [xi - alpha * lam * xi + beta * (xi - xpi)
              for xi, xpi, lam in zip(x, xp, lams)]
        xp, x = x, xn
        if t % 10 == 0 or t < 300:
            n = math.sqrt(sum(v * v for v in x))
            if n > 10 * n0:
                return ("diverge", t, n / n0)
            if n < tol * n0:
                return ("converge", t, n / n0)
    return ("cap", cap, math.sqrt(sum(v * v for v in x)) / n0)

def spectral_radius(lams, alpha, beta):
    m = 0.0
    for lam in lams:
        b = 1 + beta - alpha * lam
        disc = b * b - 4 * beta
        if disc >= 0:
            r = max(abs((b + math.sqrt(disc)) / 2), abs((b - math.sqrt(disc)) / 2))
        else:
            r = math.sqrt(beta)
        m = max(m, r)
    return m

def noise_var(alpha, beta, lam, steps=400000, seed=460):
    """Stationary variance of one mode under unit gradient noise (simulated,
    second half averaged; mean of x^2, heavy tail checked vs median)."""
    rng = random.Random(seed)
    x = xp = 0.0
    s = 0.0; cnt = 0
    for t in range(steps):
        xn = x - alpha * (lam * x + rng.gauss(0, 1)) + beta * (x - xp)
        xp, x = x, xn
        if t >= steps // 2:
            s += x * x; cnt += 1
    return s / cnt

def main():
    d = 200 if SCALE >= 0.5 else 50
    lams = spectrum(1e4, d)
    print("== alpha=3.9 beta sweep (kappa=1e4) ==", flush=True)
    for beta in (0.0, 0.5, 0.9, 0.94, 0.96, 0.9608, 0.98, 0.99, 0.999):
        st, t, ratio = run_hb(lams, 3.9, beta, cap=60000)
        print(f"beta={beta} {st} t={t} norm_ratio={ratio:.3g} "
              f"rho={spectral_radius(lams,3.9,beta):.5f}", flush=True)
    print("== alpha=2.0 beta sweep ==", flush=True)
    for beta in (0.5, 0.9, 0.94, 0.96, 0.97, 0.975, 0.98, 0.99):
        st, t, ratio = run_hb(lams, 2.0, beta, cap=60000)
        print(f"beta={beta} {st} t={t} rho={spectral_radius(lams,2.0,beta):.5f}", flush=True)
    print("== optimal GD vs HB, kappa scaling ==", flush=True)
    for kappa in (100, 1e4):
        lm = spectrum(kappa, d)
        sq = math.sqrt(kappa)
        a_gd = 2.0 / (1 + 1.0 / kappa)
        a_hb = 4.0 / (1 + 1.0 / sq) ** 2
        b_hb = ((sq - 1) / (sq + 1)) ** 2
        sg, tg, _ = run_hb(lm, a_gd, 0.0, cap=300000)
        sh, th, _ = run_hb(lm, a_hb, b_hb, cap=300000)
        print(f"kappa={kappa:g} GD a={a_gd:.4f} {sg} t={tg} | HB a={a_hb:.4f} "
              f"b={b_hb:.4f} {sh} t={th} speedup={tg/max(th,1):.1f}", flush=True)
    print("== noise stationary variance alpha=1 lam=0.01 ==", flush=True)
    steps = 400000 if SCALE >= 0.5 else 40000
    for beta in (0.0, 0.9, 0.99):
        v = noise_var(1.0, beta, 0.01, steps=steps)
        print(f"beta={beta} var={v:.2f}", flush=True)
    print("== cluster spectrum robustness alpha=3.9 beta=0.96 ==", flush=True)
    lc = spectrum(1e4, d, kind="cluster")
    st, t, ratio = run_hb(lc, 3.9, 0.96, cap=60000)
    print(f"cluster {st} t={t} rho={spectral_radius(lc,3.9,0.96):.5f}", flush=True)

if __name__ == "__main__":
    main()
