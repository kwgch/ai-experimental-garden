#!/usr/bin/env python3
"""exp544: chained Bell inequality -- absolute gap grows, noise threshold dies.

S_chain = sum over 2N correlators with one sign flip; classical bound 2N-2,
quantum value 2N cos(pi/2N) at equally spaced angles. Visibility threshold
v_c = (2N-2)/(2N cos(pi/2N)). Deterministic enumeration for N=3,5.
Fixed total pair budget split over 2N correlators: z-score optimum in N
moves with v. Finite-sample MC at v=0.85, 1000 pairs/correlator.
"""
import itertools
import math
import random
import statistics


def quantum_S(N, v=1.0):
    return v * 2 * N * math.cos(math.pi / (2 * N))


def classical_bound(N):
    return 2 * N - 2


def v_crit(N):
    return classical_bound(N) / quantum_S(N)


def deterministic_max(N):
    """Assignments A_1..A_N, B_1..B_N in {+1,-1}.
    S = sum_i A_i B_i + sum_i A_{i+1} B_i (A_{N+1}:=A_1) with last term flipped:
    standard chained form sum_{i} [A_i B_i + A_{i+1} B_i] - 2 A_1 B_N ... we use
    S = sum_{i=1..N} A_i B_i + sum_{i=1..N-1} A_{i+1} B_i - A_1 B_N  (2N terms)."""
    best = -10**9
    for bits in itertools.product([1, -1], repeat=2 * N):
        A, B = bits[:N], bits[N:]
        s = sum(A[i] * B[i] for i in range(N))
        s += sum(A[i + 1] * B[i] for i in range(N - 1))
        s -= A[0] * B[N - 1]
        best = max(best, s)
    return best


def z_fixed_budget(N, v, budget=20000):
    per = budget / (2 * N)
    E = v * math.cos(math.pi / (2 * N))
    sd = math.sqrt(2 * N * (1 - E * E) / per)
    return (quantum_S(N, v) - classical_bound(N)) / sd, sd


def mc_violation(N, v, n_pairs, reps, rng):
    E = v * math.cos(math.pi / (2 * N))
    signs = [1] * (2 * N - 1) + [-1]
    viol = 0
    samp = []
    for _ in range(reps):
        s = 0.0
        for sg in signs:
            # flipped term has expectation -E in quantum value; estimator of
            # signed correlator: xy=+1 prob (1+sg*E)/2 then multiply by sg
            k = rng.binomialvariate(n_pairs, (1 + sg * E) / 2)
            s += sg * (2 * k / n_pairs - 1)
        samp.append(s)
        viol += s > classical_bound(N)
    return viol / reps, statistics.mean(samp), statistics.pstdev(samp)


def main():
    rng = random.Random(544)
    for N in [2, 3, 4, 5, 10, 20, 50]:
        print(f"N={N:2d} S_Q={quantum_S(N):.6f} bound={classical_bound(N)} "
              f"gap={quantum_S(N)-classical_bound(N):.6f} v_c={v_crit(N):.6f} ratio={quantum_S(N)/classical_bound(N):.6f}")
    for N in [2, 3, 5]:
        print(f"deterministic max N={N}: {deterministic_max(N)} (bound {classical_bound(N)})")
    for v in [1.0, 0.95, 0.9, 0.85]:
        zs = {N: z_fixed_budget(N, v)[0] for N in [2, 3, 4, 5, 10, 20]}
        best = max(zs, key=zs.get)
        print(f"fixed budget 20000 v={v}: z=" +
              " ".join(f"N{N}:{z:.2f}" for N, z in zs.items()) + f"  best N={best}")
    for N in [2, 3, 5, 10]:
        rate, mean, sd = mc_violation(N, 0.85, 1000, 2000, rng)
        print(f"MC v=0.85 N={N}: violation rate={rate:.4f} mean S={mean:.4f} sd={sd:.4f} bound={classical_bound(N)}")


if __name__ == "__main__":
    main()
