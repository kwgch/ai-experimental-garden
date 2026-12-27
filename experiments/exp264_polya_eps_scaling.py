"""exp264 (follow-up, Uncertainty264): asymmetric Polya near symmetry.

Red reinforced by 1+eps, black by 1, initial 1 vs 1 (unless stated).
Stochastic-approximation derivation: with x = red share, T = total mass,
E[dx] per draw = eps*x*(1-x)/T, so in tau=log T, dx/dtau = eps*x*(1-x):
logit(x) drifts by eps*log n on top of the early-phase random logit
(symmetric limit: x uniform). Test median / P(>0.9) / scaling collapse.

Centre check: eps, draws n, initial amounts; mean/median/sd separated
(share distribution is wide, mean alone is not the headline).
"""
import numpy as np


def simulate(rng, a, b, cr, cb, checkpoints, trials):
    red = np.full(trials, float(a))
    black = np.full(trials, float(b))
    out = {}
    step = 0
    for cp in checkpoints:
        while step < cp:
            p = red / (red + black)
            draw_red = rng.random(trials) < p
            red += cr * draw_red
            black += cb * (~draw_red)
            step += 1
        out[cp] = red / (red + black)
    return out


def report(name, f):
    se = f.std(ddof=1) / np.sqrt(len(f))
    print(f"{name}: mean={f.mean():.4f} (SE={se:.4f}) median={np.median(f):.4f} "
          f"sd={f.std(ddof=1):.4f} q10={np.quantile(f,0.1):.4f} "
          f"q90={np.quantile(f,0.9):.4f} P(>0.9)={np.mean(f>0.9):.4f}")
    return f


def main():
    trials = 2000
    for eps in (0.01, 0.03, 0.1):
        rng = np.random.default_rng(264)
        out = simulate(rng, 1, 1, 1 + eps, 1.0, [100000, 1000000], trials)
        for cp, f in out.items():
            report(f"eps={eps} n={cp}", f)
            med = np.median(f)
            logit_med = np.log(med / (1 - med))
            print(f"  logit(median)={logit_med:.4f} eps*log(n)={eps*np.log(cp):.4f} "
                  f"ratio={logit_med/(eps*np.log(cp)):.3f}")
    rng2 = np.random.default_rng(1264)
    out = simulate(rng2, 1, 1, 1.1, 1.0, [1000000], trials)
    report("eps=0.1 n=1000000 seed2", out[1000000])
    rng = np.random.default_rng(364)
    out = simulate(rng, 10, 1, 1.1, 1.0, [100000], trials)
    report("init 10v1 eps=0.1 n=100000 (robustness)", out[100000])
    out = simulate(rng, 1, 1, 1.0, 1.0, [100000], trials)
    report("eps=0 n=100000 (control)", out[100000])


if __name__ == "__main__":
    main()
