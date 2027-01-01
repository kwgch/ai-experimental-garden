#!/usr/bin/env python3
"""exp761: Parrondo's paradox -- two losing games, winning mixture.

Game A: win prob 0.5-eps. Game B: win prob 0.1-eps if capital % 3 == 0
else 0.75-eps. eps=0.005. Conditions: A, B, 50/50 random mix, deterministic
ABAB, deterministic ABB, iid alternative (B replaced by a coin with B's
marginal win rate 0.49565, mixed 50/50 with A), and eps=0.01 mix robustness.
Capital starts at 0, T steps, many reps; report mean/median capital,
P(capital>0), drift per step, residue-0 occupancy.
"""
import random
import statistics

EPS = 0.005
B_MARGINAL = 0.4956523566532093  # stationary marginal win rate of B


def win_prob(mode, capital, step, rng, eps=EPS):
    r = capital % 3
    if mode == "A":
        return 0.5 - eps
    if mode == "B":
        return (0.1 - eps) if r == 0 else (0.75 - eps)
    if mode == "mix":
        if rng.random() < 0.5:
            return 0.5 - eps
        return (0.1 - eps) if r == 0 else (0.75 - eps)
    if mode == "AB":
        if step % 2 == 0:
            return 0.5 - eps
        return (0.1 - eps) if r == 0 else (0.75 - eps)
    if mode == "ABB":
        if step % 3 == 0:
            return 0.5 - eps
        return (0.1 - eps) if r == 0 else (0.75 - eps)
    if mode == "iid_alt":
        return (0.5 - eps) if rng.random() < 0.5 else B_MARGINAL
    raise ValueError(mode)


def simulate(mode, reps=1500, T=8000, seed=761, eps=EPS):
    rng = random.Random(seed)
    finals = []
    occ0 = 0
    total_steps = 0
    for _ in range(reps):
        capital = 0
        for step in range(T):
            if capital % 3 == 0:
                occ0 += 1
            total_steps += 1
            p = win_prob(mode, capital, step, rng, eps)
            capital += 1 if rng.random() < p else -1
        finals.append(capital)
    mean = statistics.fmean(finals)
    return {
        "mode": mode,
        "eps": eps,
        "mean_capital": mean,
        "median_capital": statistics.median(finals),
        "sd_capital": statistics.pstdev(finals),
        "p_positive": sum(1 for c in finals if c > 0) / reps,
        "drift": mean / T,
        "se_drift": statistics.pstdev(finals) / (reps ** 0.5) / T,
        "occ0": occ0 / total_steps,
    }


def main():
    for mode in ["A", "B", "mix", "AB", "ABB", "iid_alt"]:
        r = simulate(mode, seed=761)
        print(f"{mode}: drift={r['drift']:+.5f} (SE {r['se_drift']:.5f}) "
              f"mean={r['mean_capital']:+.1f} median={r['median_capital']:+.1f} "
              f"sd={r['sd_capital']:.1f} P>0={r['p_positive']:.3f} occ0={r['occ0']:.4f}",
              flush=True)
    r = simulate("mix", seed=762, eps=0.01)
    print(f"mix_eps0.01: drift={r['drift']:+.5f} (SE {r['se_drift']:.5f}) "
          f"mean={r['mean_capital']:+.1f} median={r['median_capital']:+.1f} "
          f"P>0={r['p_positive']:.3f} occ0={r['occ0']:.4f}", flush=True)


if __name__ == "__main__":
    main()
