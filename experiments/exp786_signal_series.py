"""exp786 follow-up: two signals in series, r sweep kink."""
import random, statistics
from exp785_signal_wait import wait, exact

def two_signal(phi, C=60, r=0.5, reps=200000, seed=786):
    rng = random.Random(seed)
    R = r * C
    tot = []
    for _ in range(reps):
        t = rng.uniform(0, C)
        w1 = wait(t, C, R)
        w2 = wait(t + w1 + phi, C, R)
        tot.append(w1 + w2)
    return tot

if __name__ == "__main__":
    for phi in (0, 15, 30, 45):
        tot = two_signal(phi)
        print(f"phi={phi} mean={statistics.mean(tot):.3f} median={statistics.median(tot):.3f} "
              f"sd={statistics.pstdev(tot):.3f} se={statistics.pstdev(tot)/len(tot)**0.5:.3f}")
    for r in (0.1, 0.3, 0.5, 0.7, 0.9):
        em, emed = exact(60, r)
        ratio = em / emed if emed > 0 else float('inf')
        print(f"r={r} exact_mean={em:.3f} exact_median={emed:.3f} ratio={ratio:.3f}")
