"""exp441: HMC leapfrog acceptance scaling d^-1/4, trajectory resonance,
mass matrix cliff, Neal funnel centered vs non-centered.
Alternative mechanism: acceptance optimum like RWM (0.234) / eps independent
of d; high acceptance implies good mixing (tested by T=2pi resonance)."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def hmc_gaussian(d, eps, T=math.pi/2, reps=400, seed=11):
    rng = random.Random(seed)
    L = max(1, round(T/eps)); acc = 0; esjd = 0.0; dhs = []
    for _ in range(reps):
        x = [rng.gauss(0,1) for _ in range(d)]
        p = [rng.gauss(0,1) for _ in range(d)]
        x0 = x[:]
        H0 = 0.5*sum(v*v for v in x) + 0.5*sum(v*v for v in p)
        pp = [p[i]-0.5*eps*x[i] for i in range(d)]
        for s in range(L):
            x = [x[i]+eps*pp[i] for i in range(d)]
            if s < L-1:
                pp = [pp[i]-eps*x[i] for i in range(d)]
        pp = [pp[i]-0.5*eps*x[i] for i in range(d)]
        dh = 0.5*sum(v*v for v in x) + 0.5*sum(v*v for v in pp) - H0
        dhs.append(dh)
        if rng.random() < (min(1.0, math.exp(-dh)) if dh < 700 else 0.0):
            acc += 1
            esjd += sum((x[i]-x0[i])**2 for i in range(d))/d
    return dict(acc=acc/reps, esjd=esjd/reps, L=L,
                dh_mean=statistics.mean(dhs), dh_sd=statistics.pstdev(dhs))

def rwm(d, reps=3000, seed=12):
    rng = random.Random(seed)
    x = [rng.gauss(0,1) for _ in range(d)]
    step = 2.38/math.sqrt(d); acc = 0; esjd = 0.0
    for _ in range(reps):
        y = [x[i]+step*rng.gauss(0,1) for i in range(d)]
        dh = 0.5*sum(v*v for v in y) - 0.5*sum(v*v for v in x)
        if rng.random() < (min(1.0, math.exp(-dh)) if dh < 700 else 0.0):
            acc += 1; esjd += sum((y[i]-x[i])**2 for i in range(d))/d; x = y
    return dict(acc=acc/reps, esjd=esjd/reps)

def aniso(mass, eps, T=math.pi/2, reps=600, d=50, seed=13):
    rng = random.Random(seed)
    sd = [10**(-1+2*i/(d-1)) for i in range(d)]; var = [s*s for s in sd]
    L = max(1, round(T/eps)); acc = 0; es = ef = 0.0
    def H(x, p):
        return (0.5*sum(x[i]**2/var[i] for i in range(d))
                + 0.5*sum(p[i]**2*(var[i] if mass else 1.0) for i in range(d)))
    for _ in range(reps):
        x = [rng.gauss(0, sd[i]) for i in range(d)]
        p = [rng.gauss(0, 1/sd[i] if mass else 1.0) for i in range(d)]
        x0 = x[:]; H0 = H(x, p)
        pp = [p[i]-0.5*eps*x[i]/var[i] for i in range(d)]
        for s in range(L):
            x = [x[i]+eps*pp[i]*(var[i] if mass else 1.0) for i in range(d)]
            if s < L-1:
                pp = [pp[i]-eps*x[i]/var[i] for i in range(d)]
        pp = [pp[i]-0.5*eps*x[i]/var[i] for i in range(d)]
        dh = H(x, pp) - H0
        if math.isfinite(dh) and rng.random() < (min(1.0, math.exp(-dh)) if dh < 700 else 0.0):
            acc += 1; es += (x[-1]-x0[-1])**2/var[-1]; ef += (x[0]-x0[0])**2/var[0]
    return dict(acc=acc/reps, esjd_slow=es/reps, esjd_fast=ef/reps, L=L)

def funnel(eps, noncentered=False, T=2.0, iters=8000, seed=14):
    rng = random.Random(seed); d = 9; L = max(1, round(T/eps))
    v = 0.0; x = [0.0]*d; z = [0.0]*d
    def U(v, x, z):
        if noncentered:
            return v*v/18 + 0.5*sum(t*t for t in z)
        return v*v/18 + 0.5*d*v + 0.5*math.exp(-v)*sum(t*t for t in x)
    def grad(v, x, z):
        if noncentered:
            return v/9, z[:]
        ev = math.exp(-v)
        return v/9 + 0.5*d - 0.5*ev*sum(t*t for t in x), [ev*t for t in x]
    acc = div = 0; vs = []
    for it in range(iters):
        pv = rng.gauss(0,1); px = [rng.gauss(0,1) for _ in range(d)]
        v0, x0, z0 = v, x[:], z[:]
        gv, gx = grad(v, x, z)
        pv -= 0.5*eps*gv; pp = [px[i]-0.5*eps*gx[i] for i in range(d)]
        H0 = U(v, x, z) + 0.5*pv*pv + 0.5*sum(t*t for t in px)
        for s in range(L):
            v += eps*pv
            if noncentered:
                z = [z[i]+eps*pp[i] for i in range(d)]
            else:
                x = [x[i]+eps*pp[i] for i in range(d)]
            gv, gx = grad(v, x, z)
            if s < L-1:
                pv -= eps*gv; pp = [pp[i]-eps*gx[i] for i in range(d)]
        pv -= 0.5*eps*gv; pp = [pp[i]-0.5*eps*gx[i] for i in range(d)]
        dh = U(v, x, z) + 0.5*pv*pv + 0.5*sum(t*t for t in pp) - H0
        if not math.isfinite(dh) or dh > 10:
            div += 1
        if math.isfinite(dh) and rng.random() < (min(1.0, math.exp(-dh)) if dh < 700 else 0.0):
            acc += 1
        else:
            v, x, z = v0, x0, z0
        if it >= iters//4:
            vs.append(v)
    return dict(acc=acc/iters, div=div/iters, L=L,
                vmean=statistics.mean(vs),
                vfrac_neg4=sum(1 for t in vs if t < -4)/len(vs))

def main():
    reps = max(60, int(400*SCALE))
    for d, eps in [(10,0.5),(100,0.47),(1000,0.24),(1000,0.5)]:
        r = hmc_gaussian(d, eps, reps=reps)
        print(f"hmc d={d} eps={eps} L={r['L']} acc={r['acc']:.3f} esjd={r['esjd']:.3f} dh_mean={r['dh_mean']:.3f} dh_sd={r['dh_sd']:.3f}", flush=True)
    r = hmc_gaussian(10000, 0.14, reps=max(30, int(120*SCALE)))
    print(f"hmc d=10000 eps=0.14 L={r['L']} acc={r['acc']:.3f} esjd={r['esjd']:.3f} dh_mean={r['dh_mean']:.3f} dh_sd={r['dh_sd']:.3f}", flush=True)
    h = hmc_gaussian(1000, 0.24, reps=reps); w = rwm(1000, reps=max(500, int(3000*SCALE)))
    print(f"esjd_per_grad d1000 hmc={h['esjd']/h['L']:.4f} rwm={w['esjd']:.5f} rwm_acc={w['acc']:.3f} ratio={(h['esjd']/h['L'])/w['esjd']:.1f}", flush=True)
    for T in [math.pi/2, math.pi, 2*math.pi]:
        r = hmc_gaussian(100, 0.05, T=T, reps=reps)
        print(f"resonance T={T:.3f} L={r['L']} acc={r['acc']:.3f} esjd={r['esjd']:.4f}", flush=True)
    for mass, eps in [(False,0.05),(False,0.15),(False,0.21),(True,0.3),(True,0.5)]:
        r = aniso(mass, eps, reps=max(100, int(600*SCALE)))
        print(f"aniso mass={int(mass)} eps={eps} L={r['L']} acc={r['acc']:.3f} esjd_slow={r['esjd_slow']:.4f} esjd_fast={r['esjd_fast']:.3f}", flush=True)
    iters = max(1000, int(8000*SCALE))
    for nc, eps in [(False,0.25),(False,0.1),(False,0.05),(True,0.25)]:
        r = funnel(eps, noncentered=nc, iters=iters)
        print(f"funnel noncentered={int(nc)} eps={eps} L={r['L']} acc={r['acc']:.3f} div={r['div']:.4f} vmean={r['vmean']:.3f} vfrac_neg4={r['vfrac_neg4']:.3f} true_vfrac=0.091", flush=True)
    # robustness: Laplace target via gradient sign, d=20 (non-Gaussian)
    rng = random.Random(15); d = 20; eps = 0.1; L = 16; acc = 0; reps2 = max(100, int(1000*SCALE))
    for _ in range(reps2):
        x = [rng.expovariate(1)*(1 if rng.random()<0.5 else -1) for _ in range(d)]
        p = [rng.gauss(0,1) for _ in range(d)]; x0 = x[:]
        def sgn(v): return 1.0 if v > 0 else -1.0
        H0 = sum(abs(v) for v in x) + 0.5*sum(v*v for v in p)
        pp = [p[i]-0.5*eps*sgn(x[i]) for i in range(d)]
        for s in range(L):
            x = [x[i]+eps*pp[i] for i in range(d)]
            if s < L-1:
                pp = [pp[i]-eps*sgn(x[i]) for i in range(d)]
        pp = [pp[i]-0.5*eps*sgn(x[i]) for i in range(d)]
        dh = sum(abs(v) for v in x) + 0.5*sum(v*v for v in pp) - H0
        if rng.random() < (min(1.0, math.exp(-dh)) if dh < 700 else 0.0):
            acc += 1
    print(f"laplace d20 eps0.1 L16 acc={acc/reps2:.3f}", flush=True)

if __name__ == "__main__":
    main()
