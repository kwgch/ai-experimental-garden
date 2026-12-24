"""Exp057: critical site percolation largest fraction at L=256 (U61)."""
import os, random, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp054_percolation_scaling import site_trial, bond_trial

def summ(name, xs):
    sd = statistics.pstdev(xs)
    print(f"{name} mean={statistics.mean(xs):.4f} sd={sd:.4f} "
          f"se={sd/len(xs)**0.5:.4f} trials={len(xs)}")
    return statistics.mean(xs)

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(5, int(x * scale))
    pc = 0.592746
    means = {}
    for L, trials, seed in [(128, 400, 57128), (256, 150, 57256)]:
        rng = random.Random(seed)
        fracs, spans = [], 0
        for _ in range(t(trials)):
            f, s = site_trial(L, pc, rng)
            fracs.append(f); spans += s
        means[L] = summ(f"site pc L{L} maxfrac", fracs)
        print(f"site pc L{L} span_rate={spans/len(fracs):.4f}")
    print(f"ratio L256/L128={means[256]/means[128]:.4f} "
          f"(theory 2^(-5/48)={2**(-5/48):.4f})")
    rng = random.Random(57129)
    summ("bond pc0.5 L128 maxfrac",
         [bond_trial(128, 0.5, rng) for _ in range(t(400))])
