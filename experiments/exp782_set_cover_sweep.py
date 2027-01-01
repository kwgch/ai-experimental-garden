"""exp782 (follow-up to exp781): set-cover greedy ratio scaling and structure.
n scaling (16/32 at p=0.12), deterministic bait/trap instance (optimum 2 sets
of 32, bait sets steal halves), correlated sets via element popularity
weights, and m sweep (30 vs 270). Core solvers imported from exp781.
"""
import math, random, statistics as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp781_set_cover import gen_instance, greedy, optimum, run_condition

def trap_instance():
    """n=64, optimal sets A,B of 32. Bait sets each cover one more element
    than the larger remaining block part, stealing halves from both."""
    A = list(range(32)); B = list(range(32, 64))
    sets = [sum(1 << i for i in A), sum(1 << i for i in B)]
    remA, remB = A[:], B[:]
    while max(len(remA), len(remB)) > 1:
        target = max(len(remA), len(remB)) + 1
        takeA = min(len(remA), target // 2 + 1)
        takeB = min(len(remB), target - takeA)
        takeA = target - takeB
        bait = remA[:takeA] + remB[:takeB]
        sets.append(sum(1 << i for i in bait))
        remA, remB = remA[takeA:], remB[takeB:]
    return sets, (1 << 64) - 1

def popularity_weights(rng, n, sigma=1.2):
    w = [math.exp(rng.gauss(0, sigma)) for _ in range(n)]
    mean = st.fmean(w)
    return [x / mean for x in w]

def main():
    run_condition("n16 m60 p0.12", 16, 60, 0.12, 400, 784)
    run_condition("n32 m120 p0.12", 32, 120, 0.12, 300, 785)
    sets, full = trap_instance()
    g, gains = greedy(sets, full)
    opt, cap, nodes = optimum(sets, full, g)
    print(f"trap n64: sets={len(sets)} greedy={g} gains={gains} opt={opt} "
          f"ratio={g/opt:.3f} capped={cap} nodes={nodes}")
    run_condition("correlated popularity sigma1.2 n24 m90 p0.12", 24, 90, 0.12,
                  400, 786, weights_fn=popularity_weights)
    run_condition("m30 n24 p0.12", 24, 30, 0.12, 400, 787)
    run_condition("m270 n24 p0.12", 24, 270, 0.12, 400, 788)

if __name__ == "__main__":
    main()
