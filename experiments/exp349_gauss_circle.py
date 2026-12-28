"""exp349: Gauss circle problem - lattice points in a disk.

N(R) = #{(x,y) in Z^2: x^2+y^2 <= R^2}, E(R) = N(R) - pi R^2.
Naive boundary argument gives E = O(R) (perimeter many boundary cells);
curvature cancellation should give RMS(E) ~ R^{1/2} (up to log factors).
Controls: flat boundaries (diamond |x|+|y|<=R: E=2R+1 exactly;
square [-R,R]^2: E=4R+1), shifted centre (0.37,0.11), and a same-area
ellipse (a=2R, b=R/2, perimeter ratio ~1.36).
Centre check: R grid, area pi R^2, mean/median/RMS/max separated
(sign oscillation, not a heavy tail, so RMS is the headline).
Deterministic exact counts (integer isqrt for the disk).
"""
import math
from statistics import mean, median


def count_disk(R):
    """Exact lattice count in x^2+y^2<=R^2 for integer R."""
    total = 0
    R2 = R * R
    for x in range(-R, R + 1):
        ymax = math.isqrt(R2 - x * x)
        total += 2 * ymax + 1
    return total


def count_shifted(R, cx=0.37, cy=0.11):
    total = 0
    x_lo = math.ceil(cx - R)
    x_hi = math.floor(cx + R)
    for x in range(x_lo, x_hi + 1):
        rem = R * R - (x - cx) ** 2
        if rem < 0:
            continue
        dy = math.sqrt(rem)
        total += math.floor(cy + dy) - math.ceil(cy - dy) + 1
    return total


def count_ellipse(R):
    """a=2R, b=R/2, same area pi R^2. Count x^2/(4R^2)+y^2/(R^2/4)<=1."""
    total = 0
    for x in range(-2 * R, 2 * R + 1):
        rem = 1.0 - (x / (2 * R)) ** 2
        if rem < 0:
            continue
        ymax = math.floor((R / 2) * math.sqrt(rem) + 1e-9)
        total += 2 * ymax + 1
    return total


def count_diamond(R):
    return 2 * R * R + 2 * R + 1  # area 2R^2, E = 2R+1


def rms(vals):
    return math.sqrt(mean([v * v for v in vals]))


def main(scale=1.0):
    step = 10 if scale >= 1 else 100
    rmax = 10000 if scale >= 1 else 1000
    Rs = list(range(10, rmax + 1, step))
    Es = [count_disk(R) - math.pi * R * R for R in Rs]
    print(f"disk grid R=10..{rmax} step{step} n={len(Rs)}")
    bins = [(10, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 10001)]
    bin_pts = []
    for lo, hi in bins:
        vals = [e for R, e in zip(Rs, Es) if lo <= R < hi]
        rvals = [R for R in Rs if lo <= R < hi]
        if not vals:
            continue
        r = rms(vals)
        print(f"  bin[{lo},{hi}) n={len(vals)} RMS={r:.3f} mean={mean(vals):.3f} "
              f"median={median(vals):.3f} RMS/sqrt(Rmid)={r/math.sqrt(mean(rvals)):.4f} "
              f"max|E|={max(abs(v) for v in vals):.2f}")
        if lo >= 100:
            bin_pts.append((math.log(mean(rvals)), math.log(r)))
    # log-log slope of RMS vs R (bins >=100)
    if len(bin_pts) >= 2:
        mx = mean([p[0] for p in bin_pts]); my = mean([p[1] for p in bin_pts])
        slope = (sum((x - mx) * (y - my) for x, y in bin_pts)
                 / sum((x - mx) ** 2 for x, y in bin_pts))
        print(f"  log-log RMS slope (bins>=100) = {slope:.4f}")
    ratios = [abs(e) / math.sqrt(R) for R, e in zip(Rs, Es)]
    imax = max(range(len(Rs)), key=lambda i: ratios[i])
    print(f"  max|E|/sqrt(R)={ratios[imax]:.4f} at R={Rs[imax]} E={Es[imax]:.2f}")
    big = [(R, e) for R, e in zip(Rs, Es) if 5000 <= R <= 10000]
    if big:
        r = rms([e for _, e in big])
        print(f"  R5000-10000 RMS={r:.3f} RMS/sqrt(Rmid)={r/math.sqrt(mean([R for R,_ in big])):.4f} "
              f"RMS/Rmid={r/mean([R for R,_ in big]):.5f}")
    print(f"  sign fraction E>0: {mean([1.0 if e > 0 else 0.0 for e in Es]):.4f}")
    mid = [e for R, e in zip(Rs, Es) if 1000 <= R < 2000]
    if mid:
        print(f"  R1000-2000 mean={mean(mid):.3f} median={median(mid):.3f} RMS={rms(mid):.3f}")
    for R in (100, 1000, 10000):
        if R <= rmax:
            e = count_disk(R) - math.pi * R * R
            print(f"  R={R} E={e:.3f} E/sqrt(R)={e/math.sqrt(R):.4f}")
    print("flat-boundary controls (exact):")
    for R in (100, 1000):
        print(f"  diamond R={R} E={count_diamond(R)-2*R*R} (=2R+1={2*R+1}) "
              f"square E={(2*R+1)**2-4*R*R} (=4R+1={4*R+1})")
    # shifted centre and ellipse, R=100..2000 step10 (or scaled)
    Rs2 = list(range(100, 2001, step))
    base = [count_disk(R) - math.pi * R * R for R in Rs2]
    shift = [count_shifted(R) - math.pi * R * R for R in Rs2]
    ell = [count_ellipse(R) - math.pi * R * R for R in Rs2]
    print(f"R100-2000 step{step}: disk RMS={rms(base):.3f} shifted(0.37,0.11) RMS={rms(shift):.3f} "
          f"ratio={rms(shift)/rms(base):.4f}")
    print(f"  ellipse a=2R,b=R/2 RMS={rms(ell):.3f} ratio={rms(ell)/rms(base):.4f} "
          f"mean={mean(ell):.3f} median={median(ell):.3f}")
    print(f"  shifted mean={mean(shift):.3f} median={median(shift):.3f} "
          f"signfrac={mean([1.0 if e>0 else 0.0 for e in shift]):.3f}")
    # exploratory (post-headline): is the negative bias an integer-R /
    # lattice-centre artefact? half-integer R, other centres, bias fit.
    half = [count_shifted(R + 0.5, 0.0, 0.0) - math.pi * (R + 0.5) ** 2 for R in Rs2]
    print(f"  half-integer R origin centre: mean={mean(half):.3f} median={median(half):.3f} RMS={rms(half):.3f}")
    for cx, cy in ((0.5, 0.5), (0.5, 0.0), (0.0, 0.0)):
        vals = [count_shifted(R, cx, cy) - math.pi * R * R for R in Rs2]
        print(f"  centre({cx},{cy}) integer R: mean={mean(vals):.3f} RMS={rms(vals):.3f} "
              f"signfrac={mean([1.0 if e>0 else 0.0 for e in vals]):.3f}")
    for lo, hi in bins:
        vals = [e for R, e in zip(Rs, Es) if lo <= R < hi]
        rvals = [R for R in Rs if lo <= R < hi]
        if vals:
            print(f"  bias bin[{lo},{hi}) mean/Rmid^(2/3)={mean(vals)/mean(rvals)**(2/3):.4f} "
                  f"mean/sqrt(Rmid)={mean(vals)/math.sqrt(mean(rvals)):.4f} sd={math.sqrt(mean([(e-mean(vals))**2 for e in vals])):.3f}")


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
