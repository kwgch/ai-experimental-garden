"""exp310: PF ESS estimator bias scaling + tempering with MH rejuvenation (Uncertainty309)."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def ess_from_logw(logw):
    m = max(logw)
    ws = [math.exp(x-m) for x in logw]
    s = sum(ws); s2 = sum(w*w for w in ws)
    return s*s/s2

def ess_ratio(rng, d, sigma, N, reps):
    theory = (math.sqrt(1+2/sigma**2)/(1+1/sigma**2))**d
    ratios=[]; esss=[]
    for _ in range(reps):
        # ||x||^2 ~ chi2_d ; logw = -||x||^2/(2 sigma^2)
        logw = [-rng.gammavariate(d/2, 2.0)/(2*sigma**2) for _ in range(N)]
        e = ess_from_logw(logw)
        esss.append(e); ratios.append((e/N)/theory)
    return theory, statistics.median(ratios), statistics.fmean(ratios), statistics.median(esss)

def temper(rng, d, sigma, N, stages, moves, prop_sd):
    """Prior N(0,I), y=0. Tempered target var per coord 1/(1+beta/sigma^2).
    Random-scan componentwise MH rejuvenation after each resample."""
    particles = [[rng.gauss(0,1) for _ in range(d)] for _ in range(N)]
    norm2 = [sum(x*x for x in p) for p in particles]
    ancestors = list(range(N))
    beta_prev = 0.0
    for s in range(1, stages+1):
        beta = s/stages
        db = beta - beta_prev; beta_prev = beta
        logw = [-db*n2/(2*sigma**2) for n2 in norm2]
        m = max(logw); ws=[math.exp(x-m) for x in logw]; tot=sum(ws)
        # systematic resampling
        start = rng.random()/N; cum=0.0; idx=0; chosen=[]
        for i in range(N):
            u = start + i/N
            while cum + ws[idx]/tot < u:
                cum += ws[idx]/tot; idx += 1
            chosen.append(idx)
        particles = [list(particles[i]) for i in chosen]
        norm2 = [norm2[i] for i in chosen]
        ancestors = [ancestors[i] for i in chosen]
        var = 1.0/(1.0+beta/sigma**2)
        for _ in range(moves):
            for i in range(N):
                j = rng.randrange(d)
                old = particles[i][j]
                new = old + rng.gauss(0, prop_sd)
                if math.log(rng.random()) < -(new*new-old*old)/(2*var):
                    particles[i][j] = new
                    norm2[i] += new*new-old*old
    mean_x1 = statistics.fmean(p[0] for p in particles)
    var_x1 = statistics.pvariance([p[0] for p in particles])
    unique_exact = len(set(tuple(p) for p in particles))/N
    unique_anc = len(set(ancestors))/N
    return mean_x1, var_x1, unique_exact, unique_anc

def main():
    rng = random.Random(int(os.environ.get("SEED","310")))
    reps = max(4, int(16*SCALE))
    for N in (5000, 50000, 500000):
        r = reps if N < 500000 else max(4, int(10*SCALE))
        theory, med, mean, med_ess = ess_ratio(rng, 50, 1.0, N, r)
        print(f"Q1 d50 N={N} theory={theory:.3e} ratio_median={med:.3f} ratio_mean={mean:.3f} ess_median={med_ess:.1f} reps={r}")
    theory, med, mean, med_ess = ess_ratio(rng, 80, 1.0, 50000, reps)
    print(f"Q2 d80 N=50000 theory={theory:.3e} ratio_median={med:.3f} ratio_mean={mean:.3f} ess_median={med_ess:.1f}")
    # tempering conditions, shared design d=20 sigma=1
    N = int(2000*SCALE) if SCALE < 1 else 2000
    treps = max(4, int(24*SCALE))
    results = {}
    for label, moves, sd in [("moves0",0,1.2),("moves1",1,1.2),("moves5",5,1.2),
                             ("moves20",20,1.2),("moves5_sd_small",5,0.3),("moves5_sd_big",5,4.8)]:
        rows = [temper(rng, 20, 1.0, N, 10, moves, sd) for _ in range(treps)]
        rmse = math.sqrt(statistics.fmean(r[0]**2 for r in rows))
        results[label]=rmse
        print(f"TEMPER {label} rmse={rmse:.5f} var_x1={statistics.fmean(r[1] for r in rows):.4f} "
              f"unique_exact={statistics.fmean(r[2] for r in rows):.4f} unique_ancestor={statistics.fmean(r[3] for r in rows):.4f} reps={treps} N={N}")
    print(f"OPTIMAL_RMSE_N{N}={math.sqrt(0.5/N):.5f} moves5_ratio={results['moves5']/results['moves0']:.3f} moves20_over_optimal={results['moves20']/math.sqrt(0.5/N):.3f}")
    # Q6 sigma=0.5
    theory, med, mean, med_ess = ess_ratio(rng, 20, 0.5, 50000, reps)
    print(f"Q6 d20 sigma0.5 bootstrap theory={theory:.3e} ess_ratio_median={med:.3f} ess_over_N_median={med*theory:.3e}")
    # bootstrap RMSE sigma0.5: weighted mean x1, x1~N(0,1), rest norm chi2_19
    errs=[]
    for _ in range(treps):
        logw=[]; x1s=[]
        for _ in range(20000):
            x1 = rng.gauss(0,1); rest = rng.gammavariate(19/2, 2.0)
            x1s.append(x1); logw.append(-(x1*x1+rest)/(2*0.25))
        m=max(logw); ws=[math.exp(x-m) for x in logw]; tot=sum(ws)
        errs.append(sum(w*x for w,x in zip(ws,x1s))/tot)
    boot_rmse = math.sqrt(statistics.fmean(e*e for e in errs))
    rows = [temper(rng, 20, 0.5, N, 10, 5, 0.8) for _ in range(treps)]
    temp_rmse = math.sqrt(statistics.fmean(r[0]**2 for r in rows))
    print(f"Q6 sigma0.5 bootstrap_rmse_N20000={boot_rmse:.5f} temper_moves5_rmse_N{N}={temp_rmse:.5f} "
          f"unique_exact={statistics.fmean(r[2] for r in rows):.4f} unique_ancestor={statistics.fmean(r[3] for r in rows):.4f}")

if __name__ == "__main__":
    main()
