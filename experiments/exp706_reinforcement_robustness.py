"""exp706 追試: 蒸発・バイアス・alpha近傍 (exp705系)."""
import numpy as np


def simulate(alpha, T=2000, reps=2000, bias=1.0, gamma=0.0, seed=706,
             count_switches_after=None):
    """選択確率 ∝ bias*A^alpha vs B^alpha。gamma>0で毎ステップ両カウントを
    (1-gamma)倍に蒸発させてから選択し、選ばれた側に+1。"""
    rng = np.random.default_rng(seed)
    A = np.ones(reps)
    B = np.ones(reps)
    switches = np.zeros(reps, dtype=int)
    leader = np.zeros(reps, dtype=bool)  # A>B か
    for t in range(T):
        if gamma:
            A *= (1 - gamma)
            B *= (1 - gamma)
        # p = bias*A^alpha/(bias*A^alpha+B^alpha) をlogitで安定に
        logit = np.log(bias) + alpha * (np.log(np.maximum(A, 1e-300))
                                         - np.log(np.maximum(B, 1e-300)))
        p = 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))
        choose_a = rng.random(reps) < p
        A += choose_a
        B += ~choose_a
        if count_switches_after is not None and t >= count_switches_after:
            new_leader = A > B
            switches += (new_leader != leader)
            leader = new_leader
        elif count_switches_after is not None:
            leader = A > B
    share = A / (A + B)
    if count_switches_after is not None:
        return share, switches
    return share


def summarize(name, share):
    mx = np.maximum(share, 1 - share)
    print(f"{name}: mean={share.mean():.4f} median={np.median(share):.4f} "
          f"sd={share.std(ddof=1):.4f} P(A>0.5)={np.mean(share>0.5):.4f} "
          f"P(A>0.9)={np.mean(share>0.9):.4f} P(max>0.9)={np.mean(mx>0.9):.4f}")


if __name__ == "__main__":
    share, sw = simulate(2.0, T=5000, reps=1000, gamma=0.01, seed=731,
                         count_switches_after=500)
    summarize("evap gamma0.01 alpha2 T5000 reps1000", share)
    print(f"  leader switches t>500: median={np.median(sw):.1f} mean={sw.mean():.2f}")
    summarize("evap gamma0.1 alpha2 T5000 reps1000",
              simulate(2.0, T=5000, reps=1000, gamma=0.1, seed=732))
    summarize("bias1.1 alpha2 T2000 reps2000",
              simulate(2.0, bias=1.1, seed=733))
    summarize("bias2 alpha2 T2000 reps2000",
              simulate(2.0, bias=2.0, seed=734))
    summarize("bias1.1 alpha1 T2000 reps2000",
              simulate(1.0, bias=1.1, seed=735))
    summarize("alpha1.1 T2000 reps2000", simulate(1.1, seed=736))
    summarize("alpha0.9 T2000 reps2000", simulate(0.9, seed=737))
