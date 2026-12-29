"""exp443: Lanczos without reorthogonalization: ghost Ritz values are
produced roughly linearly after convergence, while orthogonality loss
can grow without ghosts (uniform spectrum). Alternative mechanism:
loss spread uniformly over vector pairs (tested via argmax pair index).
Robustness: float32 rounding of Lanczos vectors."""
import math, os, random, struct, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]

def lanczos(lam, k, seed=1, reorth=False, use_f32=False):
    n = len(lam); rng = random.Random(seed)
    q = [rng.gauss(0, 1) for _ in range(n)]
    norm = math.sqrt(sum(x * x for x in q)); q = [x / norm for x in q]
    Q = []; alphas = []; betas = []; qprev = [0.0] * n; beta = 0.0
    for j in range(k):
        Q.append(q)
        w = [lam[i] * q[i] - beta * qprev[i] for i in range(n)]
        alpha = sum(q[i] * w[i] for i in range(n)); alphas.append(alpha)
        w = [w[i] - alpha * q[i] for i in range(n)]
        if reorth:
            for qq in Q:
                c = sum(qq[i] * w[i] for i in range(n))
                w = [w[i] - c * qq[i] for i in range(n)]
        beta = math.sqrt(sum(x * x for x in w)); betas.append(beta)
        qprev = q; q = [x / beta for x in w]
        if use_f32:
            q = [f32(x) for x in q]
            norm = math.sqrt(sum(x * x for x in q)); q = [x / norm for x in q]
    return alphas, betas, Q

def orth_loss(Q):
    n = len(Q[0]); best = 0.0; pair = (0, 0)
    for a in range(len(Q)):
        for b in range(a + 1, len(Q)):
            v = abs(sum(Q[a][i] * Q[b][i] for i in range(n)))
            if v > best:
                best = v; pair = (a, b)
    return best, pair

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

SPECTRA = {
    "uniform01": [i / 199 for i in range(200)],
    "outlier5": [0.5 + 0.01 * i / 190 for i in range(190)]
                + [1.0, 1.5, 2.0, 3.0, 5.0] + [0.1 * i for i in range(5)],
    "geom": [10 ** (-3 * i / 199) for i in range(200)],
    "mult5": [1.0] * 5 + [0.01 * i / 195 for i in range(195)],
    "big_gap": [i / 199 for i in range(199)] + [2.0],
}

def run_case(name, k, seed=1, reorth=False, use_f32=False):
    lam = SPECTRA[name]
    a, b, Q = lanczos(lam, k, seed=seed, reorth=reorth, use_f32=use_f32)
    ev = tridiag_eigs(a, b[:-1])
    ghost = sum(1 for e in ev if abs(e - max(lam)) < 1e-6)
    loss, pair = orth_loss(Q)
    return ghost, loss, pair, ev[-1]

def main():
    ks = [40, 80, 120] if SCALE >= 0.5 else [40]
    for name in SPECTRA:
        for k in ks:
            g, loss, pair, top = run_case(name, k)
            print(f"plain {name} k={k} ghost={g} orth_loss={loss:.3e} "
                  f"argmax_pair={pair} ritz_top={top:.6f}", flush=True)
    for name in ["outlier5", "mult5", "uniform01"]:
        g, loss, pair, top = run_case(name, 80, reorth=True)
        print(f"reorth {name} k=80 ghost={g} orth_loss={loss:.3e} "
              f"argmax_pair={pair}", flush=True)
    seeds = range(1, 6) if SCALE >= 0.5 else range(1, 3)
    gs = []
    for s in seeds:
        g, loss, pair, top = run_case("outlier5", 80, seed=s)
        gs.append(g)
        print(f"seed outlier5 k=80 seed={s} ghost={g} orth_loss={loss:.3e} "
              f"argmax_pair={pair}", flush=True)
    print(f"seed_summary ghost_mean={statistics.mean(gs):.2f} "
          f"ghost_min={min(gs)} ghost_max={max(gs)}", flush=True)
    g, loss, pair, top = run_case("uniform01", 40, use_f32=True)
    print(f"f32 uniform01 k=40 ghost={g} orth_loss={loss:.3e} "
          f"argmax_pair={pair}", flush=True)
    g, loss, pair, top = run_case("outlier5", 40, use_f32=True)
    print(f"f32 outlier5 k=40 ghost={g} orth_loss={loss:.3e} "
          f"argmax_pair={pair}", flush=True)

if __name__ == "__main__":
    main()
