"""exp157: Hadamard quantum walk vs classical random walk.

Theory: quantum walk spreads ballistically, std/t -> sqrt(1-1/sqrt2)=0.541,
limit distribution supported on |v|<1/sqrt2 with peaks at the edges and a
hollow centre. Alternatives: classical RW (std=sqrt(t), centre mass ~1) and
a Gaussian ballistic walk with the same std (centre mass ~0.147 vs ~0.064).
Robustness: coin dephasing (measurement prob p per step, implemented as
random coin phase flips with prob p/2, which gives the same channel)
should cross over from ballistic to diffusive.
Position count: 2t+1 sites. Summaries separated: mean / median|x| / std /
centre mass / edge mass.
"""
import math
import sys


def quantum_probs(t):
    """Exact DP. Coin basis (L,R), initial coin (|L>+i|R>)/sqrt2 (symmetric).
    Returns list of probabilities over x=-t..t."""
    size = 2 * t + 1
    off = t
    L = [0j] * size
    R = [0j] * size
    s = 1.0 / math.sqrt(2.0)
    L[off] = s
    R[off] = 1j * s
    for step in range(t):
        lo = off - step - 1
        hi = off + step + 1
        nL = [0j] * size
        nR = [0j] * size
        for i in range(lo + 1, hi):
            a, b = L[i], R[i]
            if a == 0j and b == 0j:
                continue
            nL[i - 1] += (a + b) * s
            nR[i + 1] += (a - b) * s
        L, R = nL, nR
    return [abs(L[i]) ** 2 + abs(R[i]) ** 2 for i in range(size)]


def classical_probs(t):
    """Exact binomial DP over x=-t..t."""
    size = 2 * t + 1
    off = t
    p = [0.0] * size
    p[off] = 1.0
    for step in range(t):
        q = [0.0] * size
        for i in range(off - step, off + step + 1):
            if p[i]:
                q[i - 1] += 0.5 * p[i]
                q[i + 1] += 0.5 * p[i]
        p = q
    return p


def summarize(label, probs, t):
    xs = list(range(-t, t + 1))
    total = sum(probs)
    mean = sum(x * p for x, p in zip(xs, probs))
    var = sum((x - mean) ** 2 * p for x, p in zip(xs, probs))
    std = math.sqrt(var)
    # median of |x|
    acc, med = 0.0, t
    for a in range(t + 1):
        acc += probs[t + a] + (probs[t - a] if a else 0.0)
        if acc >= 0.5:
            med = a
            break
    centre = sum(p for x, p in zip(xs, probs) if abs(x) < 0.1 * t)
    edge = sum(p for x, p in zip(xs, probs) if abs(x) > 0.65 * t)
    beyond = sum(p for x, p in zip(xs, probs) if abs(x) > 0.75 * t)
    print(f"{label}: t={t} total={total:.12f} mean={mean:.4f} std={std:.3f} "
          f"std/t={std/t:.4f} std/sqrt(t)={std/math.sqrt(t):.4f} "
          f"median|x|/t={med/t:.4f} P(|x|<0.1t)={centre:.4f} "
          f"P(|x|>0.65t)={edge:.4f} P(|x|>0.75t)={beyond:.6f}", flush=True)
    return std


def decoherence_std(t, p_meas, n_traj, seed):
    """Ensemble of trajectories with random coin phase flips (prob p/2 per
    step = coin measurement with prob p channel). Returns (std, se_of_std)
    of the ensemble position distribution, estimated per-trajectory:
    each trajectory contributes its own distribution moments; the ensemble
    variance is the mean of per-trajectory E[x^2] (mean 0 by symmetry)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    size = 2 * t + 1
    off = t
    s = 1.0 / math.sqrt(2.0)
    L = np.zeros((n_traj, size), dtype=complex)
    R = np.zeros((n_traj, size), dtype=complex)
    L[:, off] = s
    R[:, off] = 1j * s
    xs = np.arange(-t, t + 1, dtype=float)
    for step in range(t):
        if p_meas > 0:
            flip = rng.random(n_traj) < (p_meas / 2.0)
            R[flip] *= -1.0
        a = (L + R) * s
        b = (L - R) * s
        nL = np.zeros_like(L)
        nR = np.zeros_like(R)
        nL[:, :-1] = a[:, 1:]
        nR[:, 1:] = b[:, :-1]
        L, R = nL, nR
    probs = np.abs(L) ** 2 + np.abs(R) ** 2
    ex2 = probs @ (xs ** 2)
    ex = probs @ xs
    var = ex2.mean() - ex.mean() ** 2
    # SE of variance across trajectories -> SE of std by delta method
    se_var = ex2.std(ddof=1) / math.sqrt(n_traj)
    std = math.sqrt(var)
    return std, se_var / (2.0 * std)


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        summarize("smoke quantum", quantum_probs(100), 100)
        summarize("smoke classical", classical_probs(100), 100)
        std, se = decoherence_std(50, 0.05, 200, 157001)
        print(f"smoke decoherence p=0.05 t=50 std={std:.3f} (SE {se:.3f}) "
              f"std/t={std/50:.4f}", flush=True)
        return
    for t in (200, 1000):
        summarize("quantum", quantum_probs(t), t)
    summarize("classical", classical_probs(1000), 1000)
    # Gaussian ballistic alternative with same std as quantum limit
    sig = math.sqrt(1 - 1 / math.sqrt(2))
    centre_g = math.erf(0.1 / (sig * math.sqrt(2)))
    print(f"gaussian-ballistic alternative: std/t={sig:.4f} "
          f"P(|x|<0.1t)={centre_g:.4f}", flush=True)
    for p in (0.01, 0.05, 0.2):
        std, se = decoherence_std(400, p, 2000, 157100 + int(p * 1000))
        print(f"decoherence p={p}: t=400 traj=2000 std={std:.3f} "
              f"(SE {se:.3f}) std/t={std/400:.4f} "
              f"std/sqrt(t)={std/20:.3f}", flush=True)
    std, se = decoherence_std(400, 0.05, 2000, 777157)
    print(f"decoherence p=0.05 altseed: std={std:.3f} (SE {se:.3f}) "
          f"std/t={std/400:.4f}", flush=True)


if __name__ == "__main__":
    main()
