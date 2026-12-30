#!/usr/bin/env python3
"""exp543: CHSH classical saturation, quantum value, noise/angle robustness.

S = E(a,b)+E(a,b')+E(a',b)-E(a',b').
Classical: deterministic assignments A,A',B,B' in {+1,-1} (16 strategies),
plus shared-randomness convex mixtures (alternative mechanism).
Quantum: |Phi+> with observables cos(t) Z + sin(t) X, exact expectation
via explicit 4x4 matrices; Werner visibility v scales E; Bob angle
misalignment delta as robustness variant. Finite-sample MC with
P(x,y) = (1+xyE)/4 (zero marginals).
"""
import itertools
import math
import random
import statistics
from collections import Counter


def deterministic_S(A, Ap, B, Bp):
    return A * B + A * Bp + Ap * B - Ap * Bp


def all_deterministic():
    return [deterministic_S(*s) for s in itertools.product([1, -1], repeat=4)]


def obs(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, s], [s, -c]]


def kron2(M, N):
    return [[M[i // 2][j // 2] * N[i % 2][j % 2] for j in range(4)] for i in range(4)]


def quantum_E(a, b):
    """<Phi+| O(a) x O(b) |Phi+>, Phi+ = (|00>+|11>)/sqrt2."""
    K = kron2(obs(a), obs(b))
    psi = [1 / math.sqrt(2), 0.0, 0.0, 1 / math.sqrt(2)]
    return sum(psi[i] * K[i][j] * psi[j] for i in range(4) for j in range(4))


def quantum_S(v=1.0, delta=0.0):
    a, ap = 0.0, math.pi / 2
    b, bp = math.pi / 4 + delta, -math.pi / 4 + delta
    Es = [quantum_E(a, b), quantum_E(a, bp), quantum_E(ap, b), quantum_E(ap, bp)]
    return v * (Es[0] + Es[1] + Es[2] - Es[3]), [v * e for e in Es]


def mc_S(v, n_pairs, reps, rng):
    _, Es = quantum_S(v=v)
    signs = [1, 1, 1, -1]
    out = []
    for _ in range(reps):
        s = 0.0
        for E, sg in zip(Es, signs):
            # xy = +1 with prob (1+E)/2
            k = rng.binomialvariate(n_pairs, (1 + E) / 2)
            s += sg * (2 * k / n_pairs - 1)
        out.append(s)
    return out


def main():
    rng = random.Random(543)
    det = all_deterministic()
    print("deterministic S distribution:", dict(Counter(det)))
    # shared randomness: Dirichlet(1) mixture over 16 strategies
    mix_abs = []
    for _ in range(10000):
        w = [rng.expovariate(1.0) for _ in det]
        tot = sum(w)
        mix_abs.append(abs(sum(wi * si for wi, si in zip(w, det)) / tot))
    print(f"shared-randomness max|S|={max(mix_abs):.4f} mean|S|={statistics.mean(mix_abs):.4f}")
    S, Es = quantum_S()
    print(f"quantum S={S:.6f} (2sqrt2={2*math.sqrt(2):.6f}) E={['%.4f'%e for e in Es]}")
    for v in [0.6, 1 / math.sqrt(2), 0.75, 0.85, 1.0]:
        print(f"  v={v:.4f} S={quantum_S(v=v)[0]:.6f}")
    print(f"  v_c={1/math.sqrt(2):.6f}")
    for ddeg in [0, 5, 10, 20, 30, 45]:
        Sd = quantum_S(delta=math.radians(ddeg))[0]
        print(f"  delta={ddeg:2d}deg S={Sd:.6f} 2sqrt2cos={2*math.sqrt(2)*math.cos(math.radians(ddeg)):.6f}")
    for v in [1.0, 0.75, 0.65]:
        samp = mc_S(v, 1000, 4000, rng)
        viol = sum(1 for s in samp if s > 2) / len(samp)
        print(f"MC v={v}: mean={statistics.mean(samp):.4f} median={statistics.median(samp):.4f} "
              f"sd={statistics.pstdev(samp):.4f} P(S>2)={viol:.4f} (SE of mean {statistics.pstdev(samp)/math.sqrt(len(samp)):.4f})")


if __name__ == "__main__":
    main()
