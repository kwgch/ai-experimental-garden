"""exp442 follow-up (Uncertainty442): do nested (Clenshaw-Curtis) nodes or
randomization cure adaptive Simpson's spike/alias blindness?
Alternative: random shift cures aliasing like jitter does."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def adaptive(f, a, b, tol=1e-9, maxdepth=20):
    cnt = [0]
    def F(x):
        cnt[0] += 1; return f(x)
    def simp(a, b, fa, fb, fm):
        return (b-a)/6*(fa+4*fm+fb)
    def rec(a, b, fa, fb, fm, S, tol, depth):
        m = (a+b)/2; lm = (a+m)/2; rm = (m+b)/2
        flm = F(lm); frm = F(rm)
        Sl = simp(a, m, fa, fm, flm); Sr = simp(m, b, fm, fb, frm)
        if depth <= 0 or abs(Sl+Sr-S) < 15*tol:
            return Sl+Sr+(Sl+Sr-S)/15
        return (rec(a, m, fa, fm, flm, Sl, tol/2, depth-1)
                + rec(m, b, fm, fb, frm, Sr, tol/2, depth-1))
    fa, fb, fm = F(a), F(b), F((a+b)/2)
    return rec(a, b, fa, fb, fm, simp(a, b, fa, fb, fm), tol, maxdepth), cnt[0]

def panels(f, K, shift=0.0, tol=1e-9):
    if shift:
        bounds = [0.0] + [(i+shift)/K for i in range(1, K)] + [1.0]
    else:
        bounds = [i/K for i in range(K+1)]
    tot = 0.0; cnt = 0
    for i in range(K):
        v, c = adaptive(f, bounds[i], bounds[i+1], tol/K)
        tot += v; cnt += c
    return tot, cnt

def cc_weights(N):
    w = []
    for j in range(N+1):
        theta = math.pi*j/N; s = 0.0
        for k in range(1, N//2+1):
            b = 2 if k < N//2 else 1
            s += b/(4*k*k-1)*math.cos(2*k*theta)
        w.append((2.0/N)*(1-s) if j not in (0, N) else (1.0/N)*(1-s))
    return w

def cc(f, N, w=None):
    w = w or cc_weights(N)
    return 0.5*sum(w[j]*f(0.5*(math.cos(math.pi*j/N)+1)) for j in range(N+1))

def spike_panels(sigma, K, shift_mode, reps, seed=21):
    rng = random.Random(seed); true = sigma*math.sqrt(2*math.pi)
    found = 0; evals = []
    for _ in range(reps):
        mu = rng.uniform(0.05, 0.95)
        f = lambda x, mu=mu: math.exp(-0.5*((x-mu)/sigma)**2)
        est, c = panels(f, K, rng.random() if shift_mode else 0.0)
        found += est > 0.5*true; evals.append(c)
    return found/reps, statistics.median(evals)

def spike_jitter(sigma, K, reps, seed=22):
    rng = random.Random(seed); true = sigma*math.sqrt(2*math.pi)
    ratios = []
    for _ in range(reps):
        mu = rng.uniform(0.05, 0.95); est = 0.0
        for i in range(K):
            u = (i+rng.random())/K
            est += math.exp(-0.5*((u-mu)/sigma)**2)/K
        ratios.append(est/true)
    return (sum(1 for r in ratios if r > 0.5)/reps,
            statistics.median(ratios), statistics.mean(ratios))

def spike_cc(sigma, N, reps, seed=23):
    rng = random.Random(seed); true = sigma*math.sqrt(2*math.pi)
    w = cc_weights(N); ratios = []
    for _ in range(reps):
        mu = rng.uniform(0.05, 0.95)
        est = cc(lambda x, mu=mu: math.exp(-0.5*((x-mu)/sigma)**2), N, w)
        ratios.append(est/true)
    return (sum(1 for r in ratios if r > 0.5)/reps,
            statistics.median(ratios), statistics.mean(ratios))

def main():
    reps = max(40, int(400*SCALE))
    for K in [8, 16, 32]:
        r, med = spike_panels(0.001, K, False, reps)
        print(f"spike sigma0.001 det K={K} reps={reps} found={r:.3f} evals_med={med:.0f}", flush=True)
    r, med = spike_panels(0.001, 8, True, reps)
    print(f"spike sigma0.001 shift K=8 reps={reps} found={r:.3f} evals_med={med:.0f}", flush=True)
    for K in [128, 512]:
        found, med, mean = spike_jitter(0.001, K, reps)
        print(f"spike jitter K={K} found={found:.3f} ratio_med={med:.3f} ratio_mean={mean:.3f}", flush=True)
    for N in [128, 256, 512]:
        found, med, mean = spike_cc(0.001, N, reps)
        print(f"spike CC N={N} found={found:.3f} ratio_med={med:.3f} ratio_mean={mean:.3f}", flush=True)
    # alias
    f = lambda x: math.sin(2*math.pi*128*x + 0.37)**2
    v, c = panels(f, 32)
    print(f"alias det K32 value={v:.6f} evals={c} true=0.5", flush=True)
    rng = random.Random(24); ests = []
    for _ in range(max(40, int(200*SCALE))):
        est, c = panels(f, 32, rng.random())
        ests.append(est)
    print(f"alias shift K32 mean={statistics.mean(ests):.3f} med_abs_err={statistics.median([abs(e-0.5) for e in ests]):.3f} sd={statistics.pstdev(ests):.3f}", flush=True)
    for K in [512, 2048]:
        rng = random.Random(25); ests = []
        for _ in range(max(40, int(200*SCALE))):
            ests.append(sum(f((i+rng.random())/K) for i in range(K))/K)
        print(f"alias jitter K={K} mean={statistics.mean(ests):.4f} sd={statistics.pstdev(ests):.4f}", flush=True)
    for N in [128, 256, 512]:
        print(f"alias CC N={N} value={cc(f, N):.6f} err={abs(cc(f, N)-0.5):.3g}", flush=True)
    # smooth + endpoint singularity: nested CC convergence
    g = lambda x: math.exp(math.sin(2*math.pi*x))
    true_g = cc(g, 256)
    for N in [8, 16, 32]:
        print(f"smooth CC N={N} err={abs(cc(g, N)-true_g):.3g} unique_evals_cumulative={N+1}", flush=True)
    v, c = adaptive(g, 0.0, 1.0, tol=1e-10)
    print(f"smooth adaptive Simpson tol1e-10 err={abs(v-true_g):.3g} evals={c}", flush=True)
    for N in [128, 256, 512]:
        print(f"sqrt CC N={N} err={abs(cc(math.sqrt, N)-2/3):.3g}", flush=True)
    # robustness: spike near endpoint, CC clustering vs panels
    rng = random.Random(26); w = cc_weights(128); ratios = []
    for _ in range(reps):
        mu = rng.uniform(0.0, 0.02)
        est = cc(lambda x, mu=mu: math.exp(-0.5*((x-mu)/0.001)**2), 128, w)
        ratios.append(est/(0.001*math.sqrt(2*math.pi)))
    print(f"spike endpoint CC N128 found={sum(1 for r in ratios if r>0.5)/reps:.3f} ratio_med={statistics.median(ratios):.3f}", flush=True)

if __name__ == "__main__":
    main()
