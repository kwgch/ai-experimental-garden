"""exp199: Wright-Fisher drift -- fixation, absorption time, heterozygosity.

Diploid N, gene copies M=2N. Each generation count ~ Binomial(M, p'),
p'=p neutral, p'=p(1+s)/(1+s p) with gametic selection.
Diffusion predictions: fixation=p0; mean absorption 4N*ln2 at p0=1/2;
heterozygosity ratio (1-1/(2N))^t; selection fixation
(1-exp(-4N s p0))/(1-exp(-4N s)).
"""
import sys
import numpy as np


def run(N, p0, s, trials, rng, t_snap=None, t_max=20000):
    M = 2 * N
    count = np.full(trials, int(round(p0 * M)), dtype=np.int64)
    absorb_t = np.full(trials, -1, dtype=np.int64)
    snap_p = None
    if t_snap == 0:
        snap_p = count / M
    alive = (count > 0) & (count < M)
    if snap_p is None and t_snap is not None and not alive.any():
        snap_p = count / M
    for t in range(1, t_max + 1):
        if not alive.any():
            if snap_p is None and t_snap is not None and t >= t_snap:
                snap_p = count / M
            break
        p = count[alive] / M
        if s != 0.0:
            p = p * (1 + s) / (1 + s * p)
        count[alive] = rng.binomial(M, p)
        newly = alive & ((count == 0) | (count == M))
        absorb_t[newly] = t
        alive = (count > 0) & (count < M)
        if t_snap is not None and t == t_snap:
            snap_p = count / M
    return count, absorb_t, snap_p


def stats(x):
    x = np.asarray(x, float)
    return (f"mean={x.mean():.4f} se={x.std(ddof=1)/np.sqrt(len(x)):.4f} "
            f"median={np.median(x):.4f} sd={x.std(ddof=1):.4f}")


def main():
    smoke = "--smoke" in sys.argv
    trials = 2000 if smoke else 40000
    rng = np.random.default_rng(199001)
    N, p0 = 100, 0.5
    count, at, snap = run(N, p0, 0.0, trials, rng, t_snap=200)
    fixed = (count == 2 * N)
    print(f"neutral N={N} trials={trials} unabsorbed={(at<0).mean():.5f}")
    print("fixation_rate", f"{fixed.mean():.4f}",
          f"se={np.sqrt(fixed.mean()*(1-fixed.mean())/trials):.4f}")
    print("absorb_time_over_N", stats(at[at >= 0] / N))
    print("absorbed_by_200", f"{(at<=200).mean():.4f}")
    het = 2 * snap * (1 - snap)
    print("het_ratio_t200_uncond", f"{het.mean()/0.5:.4f}",
          f"se={het.std(ddof=1)/np.sqrt(trials)/0.5:.4f}",
          "exact", f"{(1-1/(2*N))**200:.4f}")
    unabs = (snap > 0) & (snap < 1)
    print("het_ratio_t200_unabsorbed", f"{het[unabs].mean()/0.5:.4f}",
          f"n={unabs.sum()} frac={unabs.mean():.4f}")
    for s in (0.01, -0.01):
        c2, a2, _ = run(N, p0, s, trials, rng)
        f2 = (c2 == 2 * N)
        print(f"selection s={s} fixation={f2.mean():.4f}",
              f"se={np.sqrt(f2.mean()*(1-f2.mean())/trials):.4f}",
              "diffusion", f"{(1-np.exp(-4*N*s*p0))/(1-np.exp(-4*N*s)):.4f}",
              f"unabsorbed={(a2<0).mean():.5f}")
    c3, a3, _ = run(25, p0, 0.0, trials, rng)
    print("neutral N=25 fixation", f"{(c3==50).mean():.4f}",
          "absorb_time_over_N", stats(a3[a3 >= 0] / 25))
    # alternate seed, neutral headline
    rng2 = np.random.default_rng(199002)
    c4, a4, _ = run(N, p0, 0.0, trials // 2, rng2)
    print("altseed fixation", f"{(c4==2*N).mean():.4f}",
          "absorb_time_over_N", stats(a4[a4 >= 0] / N))


if __name__ == "__main__":
    main()
