"""exp705 転移K×H: 非線形自己強化の三相 (alpha<1集中 / alpha=1一様 / alpha>1総取り).

選択確率 ∝ カウント^alpha の一般化Polya模型。初期カウント a0,b0。
"""
import numpy as np


def simulate(alpha, T=2000, reps=2000, a0=1.0, b0=1.0, seed=705):
    rng = np.random.default_rng(seed)
    A = np.full(reps, float(a0))
    B = np.full(reps, float(b0))
    for _ in range(T):
        if alpha == 0:
            p = np.full(reps, 0.5)
        else:
            # p = A^a/(A^a+B^a) を安定に
            r = (B / A) ** alpha
            p = 1.0 / (1.0 + r)
        choose_a = rng.random(reps) < p
        A += choose_a
        B += ~choose_a
    return A / (A + B)


def simulate_k(alpha, k=3, T=2000, reps=1000, seed=706):
    rng = np.random.default_rng(seed)
    C = np.ones((reps, k))
    for _ in range(T):
        W = C ** alpha
        P = W / W.sum(axis=1, keepdims=True)
        u = rng.random(reps)
        idx = (np.cumsum(P, axis=1) < u[:, None]).sum(axis=1)
        C[np.arange(reps), idx] += 1
    return C / C.sum(axis=1, keepdims=True)


def summarize(name, share):
    mx = np.maximum(share, 1 - share)
    print(f"{name}: mean={share.mean():.4f} median={np.median(share):.4f} "
          f"sd={share.std(ddof=1):.4f} P(share>0.9)={np.mean(share>0.9):.4f} "
          f"P(max>0.9)={np.mean(mx>0.9):.4f} P(max>0.99)={np.mean(mx>0.99):.4f} "
          f"P(max>0.6)={np.mean(mx>0.6):.4f} median_max={np.median(mx):.4f}")


if __name__ == "__main__":
    for alpha in [0.0, 0.5, 1.0, 1.5, 2.0]:
        summarize(f"alpha={alpha} init1,1 T2000 reps2000",
                  simulate(alpha, seed=705 + int(alpha * 10)))
    summarize("alpha=2 init10,10 T2000 reps2000",
              simulate(2.0, a0=10.0, b0=10.0, seed=725))
    shares = simulate_k(2.0, k=3, seed=726)
    winner = shares.max(axis=1)
    print(f"3択 alpha=2 T2000 reps1000: winner mean={winner.mean():.4f} "
          f"median={np.median(winner):.4f} P(winner>0.9)={np.mean(winner>0.9):.4f}")
