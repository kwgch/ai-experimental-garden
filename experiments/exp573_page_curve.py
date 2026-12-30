"""exp573: Page curve - entanglement deficit of Haar random pure states.

Reduced density matrix eigenvalues of a Haar state on A x B follow the
Wishart ensemble: G complex Gaussian A x B, rho = G G^dagger / Tr.
Entropy in nats. Page (1993) exact mean for A <= B:
  E[S] = sum_{k=B+1}^{AB} 1/k - (A-1)/(2B)
Deficit D = ln A - E[S] ~ A/(2B); at A=B, D -> 1/2 nat.
"""
import math
import statistics

import numpy as np


def page_mean_entropy(A, B):
    if A > B:
        A, B = B, A
    return sum(1.0 / k for k in range(B + 1, A * B + 1)) - (A - 1) / (2 * B)


def sample_entropies(A, B, reps, seed, real=False):
    """Return (von Neumann entropies, Renyi-2 entropies) in nats."""
    rng = np.random.default_rng(seed)
    sv, s2 = [], []
    for _ in range(reps):
        if real:
            G = rng.standard_normal((A, B))
        else:
            G = (rng.standard_normal((A, B)) + 1j * rng.standard_normal((A, B))) / math.sqrt(2)
        rho = G @ G.conj().T
        rho = rho / np.trace(rho)
        ev = np.linalg.eigvalsh(rho)
        ev = np.clip(ev, 0.0, None)
        nz = ev[ev > 1e-15]
        sv.append(float(-np.sum(nz * np.log(nz))))
        s2.append(float(-math.log(np.sum(ev * ev))))
    return sv, s2


def summarize(label, vals, max_s):
    mean = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    med = statistics.median(vals)
    print(f"{label}: n={len(vals)} mean={mean:.6f} sd={sd:.6f} se={sd/math.sqrt(len(vals)):.6f} "
          f"median={med:.6f} med-mean={med-mean:+.6f} deficit={max_s-mean:.6f}")
    return mean, sd, med


def main():
    print("== n=12, m=1..6, complex Haar, 600 reps each ==")
    deficits = {}
    for m in range(1, 7):
        A, B = 2 ** m, 2 ** (12 - m)
        sv, s2 = sample_entropies(A, B, 600, seed=573000 + m)
        mean, sd, med = summarize(f"m={m} A={A} B={B} S_vN", sv, m * math.log(2))
        deficits[m] = m * math.log(2) - mean
        print(f"   Page exact E[S]={page_mean_entropy(A, B):.6f} D_page={m*math.log(2)-page_mean_entropy(A,B):.6f} "
              f"A/(2B)={A/(2*B):.6f}")
        if m in (3, 6):
            summarize(f"m={m} S_Renyi2", s2, m * math.log(2))
            p_mean = (A + B) / (A * B + 1)
            print(f"   -ln E[purity]={-math.log(p_mean):.6f} E[purity]={p_mean:.6f}")
    print(f"D5/D4={deficits[5]/deficits[4]:.4f} D6/D5={deficits[6]/deficits[5]:.4f} "
          f"D6/D3={deficits[6]/deficits[3]:.2f}")
    print("== robustness: ratio collapse ==")
    sv, _ = sample_entropies(32, 512, 600, seed=573140)   # n=14, m=5, A/B=1/16
    mean14, _, _ = summarize("n=14 m=5 S_vN", sv, 5 * math.log(2))
    d14 = 5 * math.log(2) - mean14
    print(f"   D(14,5)/D(12,4)={d14/deficits[4]:.4f} Page D(14,5)={5*math.log(2)-page_mean_entropy(32,512):.6f}")
    sv, _ = sample_entropies(32, 32, 600, seed=573105)    # n=10, m=5 half
    summarize("n=10 m=5 half S_vN", sv, 5 * math.log(2))
    print(f"   Page D(10,5)={5*math.log(2)-page_mean_entropy(32,32):.6f}")
    # control: product state entropy is exactly 0 by construction (rank-1 rho)
    print("control product state: S=0 exact (rank-1 reduced state)")


if __name__ == "__main__":
    main()
