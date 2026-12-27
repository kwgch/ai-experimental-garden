"""exp317: Newton basins for z^3-1: fractions, iteration counts,
uncertainty exponent (fractal boundary), damped alternative, z^4-1,
real cubic 2-cycle, quadratic convergence constant."""
import cmath, math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 317

def newton(z, deg=3, lam=1.0, cap=100):
    roots = [cmath.exp(2j * math.pi * k / deg) for k in range(deg)]
    for it in range(cap + 1):
        f = z ** deg - 1
        if abs(f) < 1e-10:
            k = min(range(deg), key=lambda i: abs(z - roots[i]))
            return k, it
        if z == 0:
            return -1, it
        z = z - lam * f / (deg * z ** (deg - 1))
        if abs(z) > 1e6:
            return -1, it
    return -1, cap

def grid_stats(deg, lam=1.0):
    n = max(60, int(700 * SCALE))
    counts = [0] * deg; its = []; nonconv = 0; total = 0
    for i in range(n):
        x = -1.5 + 3.0 * i / (n - 1)
        for j in range(n):
            y = -1.5 + 3.0 * j / (n - 1)
            if x * x + y * y > 2.25:
                continue
            total += 1
            k, it = newton(complex(x, y), deg, lam)
            if k < 0:
                nonconv += 1
            else:
                counts[k] += 1; its.append(it)
    its.sort()
    return dict(total=total, frac=[c / total for c in counts],
                median=statistics.median(its), mean=sum(its) / len(its),
                q99=its[int(0.99 * len(its))], maxit=its[-1],
                nonconv=nonconv / total)

def uncertainty(deg, lam=1.0):
    rng = random.Random(SEED + deg)
    m = max(500, int(20000 * SCALE))
    pts = []
    while len(pts) < m:
        x, y = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
        if x * x + y * y <= 2.25:
            pts.append(complex(x, y))
    base = [newton(z, deg, lam)[0] for z in pts]
    out = []
    for e in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
        diff = 0
        for z, b in zip(pts, base):
            th = rng.uniform(0, 2 * math.pi)
            k = newton(z + e * complex(math.cos(th), math.sin(th)), deg, lam)[0]
            if k != b:
                diff += 1
        out.append((e, diff / m, math.sqrt(diff) / m if diff else 0.0))
    # log-log slope over eps<=1e-2 (avoid saturation at 1e-1)
    xs = [math.log(e) for e, f, _ in out if e <= 1e-2 and f > 0]
    ys = [math.log(f) for e, f, _ in out if e <= 1e-2 and f > 0]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return out, slope

def main():
    g = grid_stats(3)
    print("z3 grid total", g["total"], "frac", [round(f, 5) for f in g["frac"]],
          "median_it", g["median"], "mean_it", round(g["mean"], 3),
          "q99", g["q99"], "max", g["maxit"], "nonconv", round(g["nonconv"], 6))
    u, slope = uncertainty(3)
    print("z3 uncertainty", [(e, round(f, 5), round(se, 5)) for e, f, se in u],
          "alpha_slope", round(slope, 4), "D=", round(2 - slope, 4))
    gd = grid_stats(3, lam=0.5)
    print("damped0.5 frac", [round(f, 5) for f in gd["frac"]],
          "median_it", gd["median"], "mean_it", round(gd["mean"], 3),
          "median_ratio", round(gd["median"] / g["median"], 3),
          "mean_ratio", round(gd["mean"] / g["mean"], 3),
          "nonconv", round(gd["nonconv"], 6))
    ud, sloped = uncertainty(3, lam=0.5)
    print("damped uncertainty", [(e, round(f, 5)) for e, f, _ in ud],
          "alpha_slope", round(sloped, 4))
    g4 = grid_stats(4)
    print("z4 grid total", g4["total"], "frac", [round(f, 5) for f in g4["frac"]],
          "median_it", g4["median"], "mean_it", round(g4["mean"], 3),
          "nonconv", round(g4["nonconv"], 6))
    u4, slope4 = uncertainty(4)
    print("z4 uncertainty", [(e, round(f, 5)) for e, f, _ in u4],
          "alpha_slope", round(slope4, 4), "D=", round(2 - slope4, 4))
    # real cubic x^3-2x+2: 0->1->0 cycle; grid convergence fraction
    x = 0.0; seq = []
    for _ in range(4):
        seq.append(x); x = x - (x ** 3 - 2 * x + 2) / (3 * x * x - 2)
    root = -1.7692923542386314
    n = max(2000, int(200001 * SCALE)); conv = 0; cyc = 0; other = 0
    for i in range(n):
        x = -2 + 4 * i / (n - 1); seen = {}
        outcome = "other"
        for it in range(200):
            if abs(x - root) < 1e-9:
                outcome = "conv"; break
            key = round(x, 9)
            if key in seen:
                outcome = "cycle"; break
            seen[key] = it
            d = 3 * x * x - 2
            if d == 0:
                break
            x = x - (x ** 3 - 2 * x + 2) / d
            if abs(x) > 1e6:
                break
        if outcome == "conv": conv += 1
        elif outcome == "cycle": cyc += 1
        else: other += 1
    print("real cubic seq_from_0", seq, "conv_frac", round(conv / n, 5),
          "cycle_frac", round(cyc / n, 5), "other_frac", round(other / n, 5))
    # quadratic convergence constant near root 1
    rng = random.Random(SEED)
    ratios = []
    for _ in range(2000):
        z = 1 + 0.05 * complex(rng.gauss(0, 1), rng.gauss(0, 1))
        errs = []
        for _ in range(10):
            errs.append(abs(z - 1))
            z = z - (z ** 3 - 1) / (3 * z * z)
        for a, b in zip(errs, errs[1:]):
            if 1e-8 < a < 0.02:
                ratios.append(b / a ** 2)
    print("quad_ratio median", round(statistics.median(ratios), 4),
          "mean", round(sum(ratios) / len(ratios), 4), "n", len(ratios))

if __name__ == "__main__":
    main()
