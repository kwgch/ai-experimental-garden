"""exp446 (follow-up, Uncertainty445): periodic/selective reorthogonalization
for Lanczos ghosts. Period 2 works, period 3 collapses orthogonality yet
produces few ghosts; componentwise selective tau has loss ~460*tau until a
threshold breakdown; internal isolated eigenvalues ghost later; ghost
production saturates with spectral gap. Robustness: Householder similarity
(non-diagonal matrix with the same spectrum)."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

SPECTRA = {
    "outlier5": [0.5 + 0.01 * i / 190 for i in range(190)]
                + [1.0, 1.5, 2.0, 3.0, 5.0] + [0.1 * i for i in range(5)],
    "mult5": [1.0] * 5 + [0.01 * i / 195 for i in range(195)],
    "internal": [0.4 * i / 99 for i in range(100)]
                + [0.6 + 0.4 * i / 98 for i in range(99)] + [0.5],
}

def gap_spectrum(gap):
    return [0.5 + 0.01 * i / 198 for i in range(199)] + [0.51 + gap]

def householder_u(n):
    rng = random.Random(7)
    u = [rng.gauss(0, 1) for _ in range(n)]
    norm = math.sqrt(sum(x * x for x in u))
    return [x / norm for x in u]

def matvec(lam, q, u=None):
    if u is None:
        return [lam[i] * q[i] for i in range(len(q))]
    c = 2.0 * sum(u[i] * q[i] for i in range(len(q)))
    y = [q[i] - c * u[i] for i in range(len(q))]
    z = [lam[i] * y[i] for i in range(len(q))]
    c2 = 2.0 * sum(u[i] * z[i] for i in range(len(q)))
    return [z[i] - c2 * u[i] for i in range(len(q))]

def lanczos(lam, k, seed=1, tau=None, period=None, passes=1, householder=False):
    n = len(lam); rng = random.Random(seed)
    u = householder_u(n) if householder else None
    q = [rng.gauss(0, 1) for _ in range(n)]
    norm = math.sqrt(sum(x * x for x in q)); q = [x / norm for x in q]
    Q = []; alphas = []; betas = []; qprev = [0.0] * n; beta = 0.0
    sub_ops = 0; dot_checks = 0
    for j in range(k):
        Q.append(q)
        Aq = matvec(lam, q, u)
        w = [Aq[i] - beta * qprev[i] for i in range(n)]
        alpha = sum(q[i] * w[i] for i in range(n)); alphas.append(alpha)
        w = [w[i] - alpha * q[i] for i in range(n)]
        if period and j % period == period - 1:
            for _ in range(passes):
                for qq in Q:
                    dot_checks += 1
                    c = sum(qq[i] * w[i] for i in range(n))
                    w = [w[i] - c * qq[i] for i in range(n)]; sub_ops += 1
        elif tau is not None:
            for qq in Q:
                dot_checks += 1
                c = sum(qq[i] * w[i] for i in range(n))
                if abs(c) > tau:
                    w = [w[i] - c * qq[i] for i in range(n)]; sub_ops += 1
        beta = math.sqrt(sum(x * x for x in w)); betas.append(beta)
        qprev = q; q = [x / beta for x in w]
    return alphas, betas, Q, sub_ops, dot_checks

def orth_loss(Q):
    n = len(Q[0]); best = 0.0
    for a in range(len(Q)):
        for b in range(a + 1, len(Q)):
            v = abs(sum(Q[a][i] * Q[b][i] for i in range(n)))
            if v > best:
                best = v
    return best

def count_less(a, b, x):
    q = a[0] - x; cnt = 1 if q < 0 else 0
    for i in range(1, len(a)):
        if q == 0:
            q = 1e-300
        q = (a[i] - x) - b[i - 1] * b[i - 1] / q
        if q < 0:
            cnt += 1
    return cnt

def tridiag_eigs(a, b):
    lo = min(a) - 2 * max(b + [0]) - 1; hi = max(a) + 2 * max(b + [0]) + 1
    out = []
    for idx in range(len(a)):
        l, h = lo, hi
        for _ in range(70):
            m = (l + h) / 2
            if count_less(a, b, m) <= idx:
                l = m
            else:
                h = m
        out.append((l + h) / 2)
    return out

def run_case(lam, k, target, **kw):
    a, b, Q, sub_ops, dot_checks = lanczos(lam, k, **kw)
    ev = tridiag_eigs(a, b[:-1])
    ghost = sum(1 for e in ev if abs(e - target) < 1e-6)
    return dict(ghost=ghost, loss=orth_loss(Q), sub_ops=sub_ops,
                dot_checks=dot_checks, top=ev[-1])

def show(label, r):
    print(f"{label} ghost={r['ghost']} loss={r['loss']:.3e} "
          f"sub_ops={r['sub_ops']} dot_checks={r['dot_checks']} top={r['top']:.6f}",
          flush=True)

def main():
    big = SCALE >= 0.5
    show("period2 outlier5 k160" if big else "period2 outlier5 k40",
         run_case(SPECTRA["outlier5"], 160 if big else 40, 5.0, period=2))
    show("period3 outlier5 k120" if big else "period3 outlier5 k40",
         run_case(SPECTRA["outlier5"], 120 if big else 40, 5.0, period=3))
    if big:
        show("period3x2pass outlier5 k120",
             run_case(SPECTRA["outlier5"], 120, 5.0, period=3, passes=2))
        show("period3 mult5 k120",
             run_case(SPECTRA["mult5"], 120, 1.0, period=3))
        show("tau1e-5 mult5 k80", run_case(SPECTRA["mult5"], 80, 1.0, tau=1e-5))
        show("tau3e-5 mult5 k80", run_case(SPECTRA["mult5"], 80, 1.0, tau=3e-5))
        show("plain internal k160", run_case(SPECTRA["internal"], 160, 0.5))
        show("tau1e-8 internal k160",
             run_case(SPECTRA["internal"], 160, 0.5, tau=1e-8))
        show("plain gap10 k120", run_case(gap_spectrum(10.0), 120, 10.51))
        show("plain gap0.001 k120", run_case(gap_spectrum(0.001), 120, 0.511))
        r = run_case(SPECTRA["outlier5"], 120, 5.0, tau=1e-8)
        show("tau1e-8 outlier5 k120", r)
        full_ops = 120 * 121 // 2
        print(f"tau_ops_ratio sub/full={r['sub_ops']/full_ops:.4f} "
              f"dot/full={r['dot_checks']/full_ops:.4f} full_ops={full_ops}",
              flush=True)
        show("householder plain outlier5 k80",
             run_case(SPECTRA["outlier5"], 80, 5.0, householder=True))
        show("householder period2 outlier5 k80",
             run_case(SPECTRA["outlier5"], 80, 5.0, period=2, householder=True))

if __name__ == "__main__":
    main()
