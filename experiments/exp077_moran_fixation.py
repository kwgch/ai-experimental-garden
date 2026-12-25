"""Exp077: Moran process fixation asymmetry + absorption time + WF robustness."""
import math, random, statistics

def fixation_formula(N, i, r):
    if abs(r - 1.0) < 1e-12:
        return i / N
    return (1 - 1/r) / (1 - r**(-N)) if i == 1 else (1 - r**(-i)) / (1 - r**(-N))

def fixation_dp(N, i, r):
    # Solve via product ratios: p_i proportional to sum_{k<i} prod_{j<=k} (q_j/p_j)
    # q_j/p_j = 1/r for Moran with fitness r (birth prop. to fitness, death uniform)
    terms = [1.0]
    for k in range(1, N):
        terms.append(terms[-1] / r)
    return sum(terms[:i]) / sum(terms)

def moran_trial(rng, N, i, r):
    steps = 0
    while 0 < i < N:
        # birth: mutant with prob r*i/(r*i + (N-i)); death uniform among N
        p_birth_mut = r*i / (r*i + (N-i))
        birth_mut = rng.random() < p_birth_mut
        death_mut = rng.random() < i / N
        if birth_mut and not death_mut:
            i += 1
        elif not birth_mut and death_mut:
            i -= 1
        steps += 1
        if steps > 10_000_000:
            raise RuntimeError("runaway")
    return i == N, steps / N  # generations

def wf_trial(rng, N, i):
    gens = 0
    while 0 < i < N:
        p = i / N
        i = sum(1 for _ in range(N) if rng.random() < p)
        gens += 1
    return i == N, gens

def run(seed=20261225, trials=20000):
    rng = random.Random(seed)
    out = {}
    for label, (N, i, r) in {
        "neutral_i10": (100, 10, 1.0),
        "adv_r1.1_i1": (100, 1, 1.1),
        "weak_r1.01_i1": (100, 1, 1.01),
    }.items():
        fixes = sum(moran_trial(rng, N, i, r)[0] for _ in range(trials))
        p = fixes / trials
        out[label] = (p, math.sqrt(p*(1-p)/trials), fixation_formula(N, i, r), fixation_dp(N, i, r))
    out["disadv_r0.9_exact"] = (fixation_formula(100, 1, 0.9), fixation_dp(100, 1, 0.9))
    # absorption times, fewer trials (each ~7000 steps)
    t_trials = 3000
    moran_times = [moran_trial(rng, 100, 50, 1.0)[1] for _ in range(t_trials)]
    wf_times = [wf_trial(rng, 100, 50)[1] for _ in range(t_trials)]
    out["moran_abs_gens"] = (statistics.mean(moran_times),
                             statistics.stdev(moran_times)/math.sqrt(t_trials),
                             statistics.median(moran_times))
    out["wf_abs_gens"] = (statistics.mean(wf_times),
                          statistics.stdev(wf_times)/math.sqrt(t_trials),
                          statistics.median(wf_times))
    out["wf_moran_ratio"] = out["wf_abs_gens"][0] / out["moran_abs_gens"][0]
    out["diffusion_pred"] = -100*(0.5*math.log(0.5)+0.5*math.log(0.5))
    return out

if __name__ == "__main__":
    for seed in (20261225, 777):
        print(f"seed={seed}")
        for k, v in run(seed).items():
            print(k, v)
