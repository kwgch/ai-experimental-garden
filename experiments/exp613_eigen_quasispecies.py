"""exp613 転移C×J: Eigen準種のエラー閾値。決定論的Hammingクラス動態 vs 有限N。
sigma=2,L=20, mu_c=1-2^{-1/20}=0.03406。中心式 x*=(sigma q^L-1)/(sigma-1)。
有限Nではドリフトで中央値が沈み、閾値超えでも戻り突然変異(小成分)が残すか。
"""
import numpy as np
from math import comb

L = 20

def transition(mu):
    """T[k,j]=クラスk親からクラスj子。k個の変異座が戻り、L-k個が新たに変異。"""
    T = np.zeros((L + 1, L + 1))
    for k in range(L + 1):
        back = np.array([comb(k, a) * mu**a * (1 - mu)**(k - a) for a in range(k + 1)])
        fwd = np.array([comb(L - k, b) * mu**b * (1 - mu)**(L - k - b) for b in range(L - k + 1)])
        # j = k - a + b
        for a in range(k + 1):
            for b in range(L - k + 1):
                T[k, k - a + b] += back[a] * fwd[b]
    return T

def deterministic(mu, sigma, gens=3000):
    T = transition(mu)
    x = np.zeros(L + 1); x[0] = 1.0
    fit = np.ones(L + 1); fit[0] = sigma
    for _ in range(gens):
        x = (x * fit) @ T
        x /= x.sum()
    return x

def finite(mu, sigma, N, reps=200, gens=2000, burn=500, seed=613):
    rng = np.random.default_rng(seed)
    T = transition(mu)
    fit = np.ones(L + 1); fit[0] = sigma
    counts = np.zeros((reps, L + 1), dtype=int)
    counts[:, 0] = N
    samples = []
    first_zero = np.full(reps, -1)
    for g in range(gens):
        p = (counts * fit) @ T
        p /= p.sum(axis=1, keepdims=True)
        counts = np.array([rng.multinomial(N, pi) for pi in p])
        newly = (counts[:, 0] == 0) & (first_zero < 0)
        first_zero[newly] = g
        if g >= burn and g % 10 == 0:
            samples.append(counts[:, 0].copy())
    s = np.array(samples)  # (times, reps)
    frac = s / N
    return {
        "mean": float(frac.mean()), "median": float(np.median(frac)),
        "p_zero": float((s == 0).mean()),
        "mean_count": float(s.mean()), "median_count": float(np.median(s)),
        "rep_mean_sd": float(frac.mean(axis=0).std()),
        "frac_ever_zero": float((first_zero >= 0).mean()),
        "median_first_zero": float(np.median(first_zero[first_zero >= 0])) if (first_zero >= 0).any() else -1.0,
    }

def main():
    for sigma, mus in [(2.0, [0.01, 0.02, 0.03, 0.032, 0.04]), (4.0, [0.06])]:
        for mu in mus:
            det = deterministic(mu, sigma)
            xstar = max(0.0, (sigma * (1 - mu)**L - 1) / (sigma - 1))
            fin = finite(mu, sigma, 200)
            print(f"sigma={sigma} mu={mu} xstar_formula={xstar:.4f} det_x0={det[0]:.6g} "
                  f"det_x1={det[1]:.6g} mean_hamming={float((det*np.arange(L+1)).sum()):.2f} "
                  f"N200 mean={fin['mean']:.4f} median={fin['median']:.4f} "
                  f"median_ratio={fin['median']/det[0]:.3f} mean_ratio={fin['mean']/det[0]:.3f} "
                  f"p_zero={fin['p_zero']:.3f} frac_ever_zero={fin['frac_ever_zero']:.3f} "
                  f"median_first_zero={fin['median_first_zero']:.0f} rep_mean_sd={fin['rep_mean_sd']:.4f}", flush=True)

if __name__ == "__main__":
    main()
