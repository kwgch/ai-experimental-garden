"""exp671 transfer KxJ: Hatano-Nelson non-Hermitian chain.

H[i,i+1]=a (superdiagonal), H[i+1,i]=b (subdiagonal), a=0.5, b=1.5.
Open boundary: similar (diagonal gauge) to symmetric hopping sqrt(ab),
so eigenvalues are real, 2 sqrt(ab) cos(k pi/(N+1)), and eigenvectors
carry a geometric envelope -> skin localisation at one edge.
Periodic boundary: eigenvalues (a+b) cos k + i (a-b) sin k, an ellipse.
Symmetric a=b=1 is the alternative mechanism (extended, no boundary
dependence). Mean and median position are reported separately.
"""
import math

import numpy as np


def build(N, a, b, eps=0.0, disorder=0.0, seed=0, reversed_link=False):
    """eps interpolates open (0) to periodic (1) boundary link.

    Correct periodic link: H[0,N-1]=eps*b (coefficient of psi_{i-1}),
    H[N-1,0]=eps*a. reversed_link swaps them (one defect link).
    """
    M = np.zeros((N, N))
    for i in range(N - 1):
        M[i, i + 1] = a
        M[i + 1, i] = b
    if eps and N > 2:  # for N=2 corners coincide with off-diagonals
        if reversed_link:
            M[0, N - 1] = eps * a
            M[N - 1, 0] = eps * b
        else:
            M[0, N - 1] = eps * b
            M[N - 1, 0] = eps * a
    if disorder:
        rng = np.random.default_rng(seed)
        M[np.diag_indices(N)] = rng.uniform(-disorder, disorder, N)
    return M


def summarise(N, a, b, eps=0.0, disorder=0.0, seed=0, reversed_link=False):
    w, v = np.linalg.eig(build(N, a, b, eps, disorder, seed, reversed_link))
    p = np.abs(v) ** 2
    p = p / p.sum(axis=0, keepdims=True)
    pos = np.arange(1, N + 1, dtype=float)
    mean_pos = (pos[:, None] * p).sum(axis=0)
    cdf = np.cumsum(p, axis=0)
    med_pos = np.array([pos[np.searchsorted(cdf[:, j], 0.5)] for j in range(N)])
    ipr = (p ** 2).sum(axis=0)
    return {
        "max_im": float(np.abs(w.imag).max()),
        "mean_im": float(np.abs(w.imag).mean()),
        "median_im": float(np.median(np.abs(w.imag))),
        "frac_im_gt_01": float((np.abs(w.imag) > 0.1).mean()),
        "max_re": float(np.abs(w.real).max()),
        "mean_pos_mean": float(mean_pos.mean()),
        "mean_pos_median": float(np.median(mean_pos)),
        "med_pos_median": float(np.median(med_pos)),
        "edge_dist_mean": float(N - mean_pos.mean()),
        "ipr_mean": float(ipr.mean()),
        "ipr_median": float(np.median(ipr)),
    }


def main():
    for N in (20, 40, 60):
        s = summarise(N, 0.5, 1.5, eps=0.0)
        formula = 2 * math.sqrt(0.75) * math.cos(math.pi / (N + 1))
        print(f"OBC N={N} maxIm={s['max_im']:.3e} maxRe={s['max_re']:.4f} "
              f"formula={formula:.4f} meanPosMean={s['mean_pos_mean']:.3f} "
              f"meanPosMedian={s['mean_pos_median']:.3f} "
              f"medPosMedian={s['med_pos_median']:.1f} "
              f"edgeDistMean={s['edge_dist_mean']:.3f} "
              f"IPRmean={s['ipr_mean']:.4f} IPRmedian={s['ipr_median']:.4f}",
              flush=True)
    s = summarise(40, 0.5, 1.5, eps=1.0)
    print(f"PBC N=40 maxIm={s['max_im']:.4f} meanIm={s['mean_im']:.4f} "
          f"medianIm={s['median_im']:.4f} fracIm>0.1={s['frac_im_gt_01']:.2f} "
          f"meanPosMean={s['mean_pos_mean']:.3f} IPRmean={s['ipr_mean']:.4f}",
          flush=True)
    for eps in (0.0, 1.0):
        s = summarise(40, 1.0, 1.0, eps=eps)
        print(f"SYM eps={eps} maxIm={s['max_im']:.3e} "
              f"meanPosMean={s['mean_pos_mean']:.3f} "
              f"medPosMedian={s['med_pos_median']:.1f} "
              f"IPRmean={s['ipr_mean']:.4f}", flush=True)
    s = summarise(40, 0.9, 1.1, eps=0.0)
    print(f"WEAK a0.9/b1.1 OBC maxIm={s['max_im']:.3e} "
          f"meanPosMean={s['mean_pos_mean']:.3f} "
          f"meanPosMedian={s['mean_pos_median']:.3f} "
          f"medPosMedian={s['med_pos_median']:.1f} "
          f"edgeDistMean={s['edge_dist_mean']:.3f} "
          f"IPRmean={s['ipr_mean']:.4f}", flush=True)
    # diagonal disorder robustness, reps=200
    max_ims, means = [], []
    for seed in range(200):
        s = summarise(40, 0.5, 1.5, disorder=0.5, seed=seed)
        max_ims.append(s["max_im"])
        means.append(s["mean_pos_mean"])
    means = np.array(means)
    print(f"DISORDER W0.5 reps200 maxImOverall={max(max_ims):.3e} "
          f"meanPosGrandMean={means.mean():.4f} "
          f"seedSD={means.std(ddof=1):.4f} "
          f"SE={means.std(ddof=1) / math.sqrt(len(means)):.4f} "
          f"medianSeedMean={np.median(means):.4f}", flush=True)


if __name__ == "__main__":
    main()
