"""exp622: OR non-collapsibility without confounding; standardization rescue;
reversal impossibility at delta>=gap; ratio-only dependence."""
import random
from fractions import Fraction as F

def or_noncollapsible():
    # control 0.9 / 0.6, conditional OR=2 in both strata, balanced 50/50
    c1, c2 = F(9, 10), F(3, 5)
    def apply_or(p, orr):
        o = p/(1-p) * orr
        return o/(1+o)
    t1, t2 = apply_or(c1, 2), apply_or(c2, 2)
    tm, cm = (t1+t2)/2, (c1+c2)/2
    marg_or = (tm/(1-tm)) / (cm/(1-cm))
    print(f"T strata={float(t1):.4f},{float(t2):.4f} marginal T={float(tm):.4f} C={float(cm):.4f}")
    print(f"marginal OR={float(marg_or):.4f} (conditional 2) "
          f"RD cond={float(t1-c1):.4f},{float(t2-c2):.4f} marg={float(tm-cm):.4f} "
          f"RR cond={float(t1/c1):.4f},{float(t2/c2):.4f} marg={float(tm/cm):.4f}")
    return float(marg_or), float(tm-cm)

def standardization():
    t_std = (81/87 + 192/263)/2
    c_std = (234/270 + 55/80)/2
    print(f"standardized T={t_std:.4f} C={c_std:.4f} diff_pp={100*(t_std-c_std):+.2f}")
    return t_std, c_std

def boundary_and_ratio(n=200_000):
    for delta, gap in [(0.30, 0.30), (0.05, 0.30), (0.025, 0.15), (0.10, 0.60)]:
        rng = random.Random(622)
        rev = min_d = 0
        mn = 9.9
        for _ in range(n):
            d = delta + gap*(rng.random()-rng.random())
            rev += d < 0
            mn = min(mn, d)
        print(f"delta={delta} gap={gap} r={delta/gap:.3f} P_rev={rev/n:.4f} min_diff={mn:.4f}")

if __name__ == "__main__":
    or_noncollapsible()
    standardization()
    boundary_and_ratio()
