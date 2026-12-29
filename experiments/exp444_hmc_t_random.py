"""exp444 (Uncertainty443): HMC trajectory-length randomization.
Theory: for Gaussian rotation, lag1 = E[cos T], ESJD = 2-2E[cos T].
Uniform(0,2pi) kills resonance; +-20% jitter around 2pi leaves
E[cos T]=0.757. Funnel T-jitter / eps adaptation and anisotropic
multi-scale limits are measured as robustness / alternative checks."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def draw_T(mode, rng):
    if mode == "fixed2pi":
        return 2 * math.pi
    if mode == "fixedpi2":
        return math.pi / 2
    if mode == "unif02pi":
        return rng.uniform(0, 2 * math.pi)
    if mode == "jitter2pi":
        return 2 * math.pi * rng.uniform(0.8, 1.2)
    if mode == "exp":
        return rng.expovariate(2 / math.pi)
    raise ValueError(mode)

def gauss_chain(mode, iters=4000, seed=1, d=20, eps=0.05):
    rng = random.Random(seed)
    x = [rng.gauss(0, 1) for _ in range(d)]; xs = []; acc = 0
    esjd = 0.0; grads = 0
    for _ in range(iters):
        T = draw_T(mode, rng); L = max(1, round(T / eps)); grads += L
        p = [rng.gauss(0, 1) for _ in range(d)]; x0 = x[:]
        H0 = 0.5 * sum(v * v for v in x) + 0.5 * sum(v * v for v in p)
        pp = [p[i] - 0.5 * eps * x[i] for i in range(d)]; xx = x[:]
        for s in range(L):
            xx = [xx[i] + eps * pp[i] for i in range(d)]
            if s < L - 1:
                pp = [pp[i] - eps * xx[i] for i in range(d)]
        pp = [pp[i] - 0.5 * eps * xx[i] for i in range(d)]
        dh = 0.5 * sum(v * v for v in xx) + 0.5 * sum(v * v for v in pp) - H0
        if rng.random() < min(1.0, math.exp(-dh) if dh < 700 else 0.0):
            x = xx; acc += 1
            esjd += sum((x[i] - x0[i]) ** 2 for i in range(d)) / d
        xs.append(x[0])
    m = statistics.mean(xs); var = statistics.pvariance(xs)
    lag1 = (sum((xs[i] - m) * (xs[i + 1] - m) for i in range(len(xs) - 1))
            / ((len(xs) - 1) * var)) if var > 0 else 0.0
    return dict(acc=acc / iters, esjd=esjd / iters, lag1=lag1,
                mean_grads=grads / iters, esjd_per_grad=esjd / grads)

def funnel(mode, eps0=0.1, iters=8000, seed=14):
    """mode: fixed T=2 / jitter T~U(1,3) / adapt eps in warmup (T=2)."""
    rng = random.Random(seed); d = 9; eps = eps0
    v = 0.0; x = [0.0] * d
    def U(v, x):
        return v * v / 18 + 0.5 * d * v + 0.5 * math.exp(-v) * sum(t * t for t in x)
    def grad(v, x):
        ev = math.exp(-v)
        return v / 9 + 0.5 * d - 0.5 * ev * sum(t * t for t in x), [ev * t for t in x]
    acc = div = 0; vs = []; warm = iters // 4; prod_acc = prod_n = 0
    for it in range(iters):
        T = rng.uniform(1, 3) if mode == "jitter" else 2.0
        L = max(1, round(T / eps))
        pv = rng.gauss(0, 1); px = [rng.gauss(0, 1) for _ in range(d)]
        v0, x0 = v, x[:]
        gv, gx = grad(v, x)
        pv -= 0.5 * eps * gv; pp = [px[i] - 0.5 * eps * gx[i] for i in range(d)]
        H0 = U(v, x) + 0.5 * pv * pv + 0.5 * sum(t * t for t in px)
        # note: H0 uses momentum before half step approx via px; recompute properly
        H0 = U(v0, x0) + 0.5 * (pv + 0.5 * eps * gv) ** 2 + 0.5 * sum(t * t for t in px)
        for s in range(L):
            v += eps * pv
            x = [x[i] + eps * pp[i] for i in range(d)]
            gv, gx = grad(v, x)
            if s < L - 1:
                pv -= eps * gv; pp = [pp[i] - eps * gx[i] for i in range(d)]
        pv -= 0.5 * eps * gv; pp = [pp[i] - 0.5 * eps * gx[i] for i in range(d)]
        dh = U(v, x) + 0.5 * pv * pv + 0.5 * sum(t * t for t in pp) - H0
        ok = math.isfinite(dh) and rng.random() < (min(1.0, math.exp(-dh)) if dh < 700 else 0.0)
        if mode == "adapt" and it < warm:
            # Robbins-Monro toward acc 0.8, diminishing step
            eta = 1.0 / (10 + it * 0.05)
            log_eps = math.log(eps) + eta * ((1.0 if ok else 0.0) - 0.8)
            eps = min(0.5, max(0.005, math.exp(log_eps)))
        if not math.isfinite(dh) or dh > 10:
            div += 1
        if ok:
            acc += 1
        else:
            v, x = v0, x0
        if it >= warm:
            vs.append(v); prod_n += 1; prod_acc += 1 if ok else 0
    return dict(acc=prod_acc / max(1, prod_n), div=div / iters, eps=eps,
                vmean=statistics.mean(vs),
                vfrac_neg4=sum(1 for t in vs if t < -4) / len(vs))

def aniso(mode, iters=2000, seed=3, d=50, eps=0.02):
    """sd log-spaced 0.1..10; fastest period 2pi*0.1. Fixed T at that
    period vs T~Uniform(0, that period): slow coordinate barely moves."""
    rng = random.Random(seed)
    sd = [10 ** (-1 + 2 * i / (d - 1)) for i in range(d)]
    var = [s * s for s in sd]
    x = [rng.gauss(0, sd[i]) for i in range(d)]
    acc = 0; es_slow = es_fast = 0.0
    Tmax = 2 * math.pi * 0.1
    for _ in range(iters):
        T = Tmax if mode == "fixed_fast_period" else rng.uniform(0, Tmax)
        L = max(1, round(T / eps))
        p = [rng.gauss(0, 1) for _ in range(d)]; x0 = x[:]
        H0 = 0.5 * sum(x[i] ** 2 / var[i] for i in range(d)) + 0.5 * sum(t * t for t in p)
        pp = [p[i] - 0.5 * eps * x[i] / var[i] for i in range(d)]; xx = x[:]
        for s in range(L):
            xx = [xx[i] + eps * pp[i] for i in range(d)]
            if s < L - 1:
                pp = [pp[i] - eps * xx[i] / var[i] for i in range(d)]
        pp = [pp[i] - 0.5 * eps * xx[i] / var[i] for i in range(d)]
        dh = (0.5 * sum(xx[i] ** 2 / var[i] for i in range(d))
              + 0.5 * sum(t * t for t in pp) - H0)
        if rng.random() < min(1.0, math.exp(-dh) if dh < 700 else 0.0):
            x = xx; acc += 1
            es_slow += (x[-1] - x0[-1]) ** 2 / var[-1]
            es_fast += (x[0] - x0[0]) ** 2 / var[0]
    return dict(acc=acc / iters, esjd_slow=es_slow / iters,
                esjd_fast=es_fast / iters)

def main():
    iters = max(500, int(4000 * SCALE))
    for mode in ["fixed2pi", "fixedpi2", "unif02pi", "jitter2pi", "exp"]:
        rs = [gauss_chain(mode, iters=iters, seed=s) for s in range(3)]
        print(f"gauss {mode} acc={statistics.mean(r['acc'] for r in rs):.3f} "
              f"esjd={statistics.mean(r['esjd'] for r in rs):.3f} "
              f"lag1={statistics.mean(r['lag1'] for r in rs):.3f} "
              f"lag1_sd={statistics.pstdev([r['lag1'] for r in rs]):.3f} "
              f"mean_grads={statistics.mean(r['mean_grads'] for r in rs):.1f} "
              f"esjd_per_grad={statistics.mean(r['esjd_per_grad'] for r in rs):.4f}",
              flush=True)
    fiters = max(1000, int(8000 * SCALE))
    for mode in ["fixed", "jitter", "adapt"]:
        r = funnel(mode, iters=fiters)
        print(f"funnel {mode} acc={r['acc']:.3f} div={r['div']:.4f} "
              f"eps={r['eps']:.4f} vmean={r['vmean']:.3f} "
              f"vfrac_neg4={r['vfrac_neg4']:.3f} true=0.091", flush=True)
    aiters = max(400, int(2000 * SCALE))
    for mode in ["fixed_fast_period", "unif_fast_period"]:
        r = aniso(mode, iters=aiters)
        print(f"aniso {mode} acc={r['acc']:.3f} esjd_slow={r['esjd_slow']:.4f} "
              f"esjd_fast={r['esjd_fast']:.3f}", flush=True)

if __name__ == "__main__":
    main()
