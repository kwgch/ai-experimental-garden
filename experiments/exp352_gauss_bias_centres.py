"""exp352 follow-up (Uncertainty351): Gauss circle bias vs centre / R offset.
B = mean(E)/mean(R^(2/3)) over R=100..2000 step20 (exp349 used step10).
Centre grid cx,cy in {0,.1,...,.5}; R-offset delta in {0,.1,...,.9} at origin;
ellipse aspect a/b in {1,2,4,8} same area; origin bin-mean slope R100-10000.
Alternative mechanism: bias smooth in centre (then (0.1,0) ~ origin) vs
rational-alignment spikes (only low-denominator centres large).
Centre check: R grid, mean/median/RMS separated; deterministic counts.
"""
import math
from statistics import mean, median

def count_shifted(R, cx, cy):
    total = 0
    for x in range(math.ceil(cx-R), math.floor(cx+R)+1):
        rem = R*R - (x-cx)**2
        if rem < 0: continue
        dy = math.sqrt(rem)
        total += math.floor(cy+dy) - math.ceil(cy-dy) + 1
    return total

def count_disk(R):
    return sum(2*math.isqrt(R*R-x*x)+1 for x in range(-R, R+1))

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
    grid = {}
    for cx in (0, .1, .2, .3, .4, .5):
        row = []
        for cy in (0, .1, .2, .3, .4, .5):
            Es = [count_shifted(R, cx, cy)-math.pi*R*R for R in Rs]
            B = mean(Es)/denom; grid[(cx, cy)] = (B, mean(Es), rms(Es))
            row.append(f"{B:+.3f}")
        print(f"  cx={cx}: B by cy0-.5: " + " ".join(row))
    small = sum(1 for B, _, _ in grid.values() if abs(B) < 0.2)
    print(f"  |B|<0.2 centres: {small}/36")
    for c in ((0,0), (.5,.5), (.5,0), (.1,0), (.37,.11)):
        if c in grid: B, mn, rm = grid[c]
        else:
            Es = [count_shifted(R, c[0], c[1])-math.pi*R*R for R in Rs]
            B, mn, rm = mean(Es)/denom, mean(Es), rms(Es)
        print(f"  centre{c} B={B:+.4f} mean={mn:.2f} RMS={rm:.2f}")
    print(f"  RMS ratio generic/origin={grid[(.1,.1)][2]/grid[(0,0)][2]:.4f} (0.37,0.11) see above")
    for delta in (0, .1, .25, .5, .75, .9):
        Es = [count_shifted(R+delta, 0, 0)-math.pi*(R+delta)**2 for R in Rs]
        print(f"  R+{delta}: B={mean(Es)/denom:+.4f} mean={mean(Es):.2f} median={median(Es):.2f} RMS={rms(Es):.2f}")
    for aspect in (1, 2, 4, 8):
        Es = [count_ellipse(R, aspect)-math.pi*R*R for R in Rs]
        print(f"  ellipse a/b={aspect}: mean={mean(Es):.2f} B={mean(Es)/denom:+.4f} RMS={rms(Es):.2f}")
    base_rms = rms([count_disk(R)-math.pi*R*R for R in Rs])
    print(f"  circle RMS(step{step})={base_rms:.2f}")
    # origin bin-mean slope, exp349 grid
    bins = [(100,300),(300,1000),(1000,3000),(3000,10001)]
    pts = []
    for lo, hi in bins:
        rvals = list(range(lo, min(hi, 10001), 10 if scale >= 1 else 100))
        Es = [count_disk(R)-math.pi*R*R for R in rvals]
        pts.append((math.log(mean(rvals)), math.log(abs(mean(Es)))))
        print(f"  origin bin[{lo},{hi}) mean={mean(Es):.2f} B={mean(Es)/mean([R**(2/3) for R in rvals]):+.4f}")
    mx, my = mean([p[0] for p in pts]), mean([p[1] for p in pts])
    slope = sum((x-mx)*(y-my) for x, y in pts)/sum((x-mx)**2 for x, y in pts)
    print(f"  origin |bin mean| log-log slope={slope:.4f}")

if __name__ == "__main__":
    import sys
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
