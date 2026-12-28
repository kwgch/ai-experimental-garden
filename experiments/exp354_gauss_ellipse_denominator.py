"""exp354 follow-up (Uncertainty354): ellipse Gauss bias vs rational semi-axes.
Aspect s: a=R*sqrt(s), b=R/sqrt(s), same area pi R^2.
Rational semi-axes: s in {1.44 (1.2,5/6), 2.25 (1.5,2/3), 4 (2,1/2),
9 (3,1/3), 16 (4,1/4)}; near-irrational controls s in {3.9,4.1,8.8,9.2}.
B = mean(E)/mean(R^(2/3)), R=100..2000 step20. Deterministic counts.
Centre check: R grid explicit, mean/median/RMS separated.
"""
import math
from statistics import mean, median

def count_ellipse(R, aspect):
    a = R*math.sqrt(aspect); b = R/math.sqrt(aspect); total = 0
    for x in range(math.ceil(-a), math.floor(a)+1):
        rem = 1.0-(x/a)**2
        if rem < 0: continue
        total += 2*math.floor(b*math.sqrt(rem)+1e-9)+1
    return total

def rms(v): return math.sqrt(mean([x*x for x in v]))

def run(scale=1.0):
    step = 20 if scale >= 1 else 100
    Rs = list(range(100, 2001, step))
    denom = mean([R**(2/3) for R in Rs])
    print(f"R100-2000 step{step} n={len(Rs)} mean_R^(2/3)={denom:.3f}")
    for aspect in (1, 1.44, 2.25, 3.9, 4, 4.1, 8, 8.8, 9, 9.2, 16):
        Es = [count_ellipse(R, aspect)-math.pi*R*R for R in Rs]
        print(f"  aspect={aspect}: a/R={math.sqrt(aspect):.4f} b/R={1/math.sqrt(aspect):.4f} "
              f"mean={mean(Es):.2f} median={median(Es):.2f} RMS={rms(Es):.2f} "
              f"B={mean(Es)/denom:+.4f} frac_neg={mean([e<0 for e in Es]):.3f}")

if __name__ == "__main__":
    import sys
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
