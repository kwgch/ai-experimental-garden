"""Exp079: Sylvester four-point problem -- convex probability vs region shape.

Four iid points; convex quadrilateral iff no point lies inside the triangle
formed by the other three. Known values: square 25/36, triangle 2/3,
disk 1-35/(12 pi^2). Robustness: Gaussian points, sheared square (affine
invariance).
"""
import math, random, statistics

def _cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

def point_in_triangle(p, a, b, c):
    d1, d2, d3 = _cross(a, b, p), _cross(b, c, p), _cross(c, a, p)
    neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (neg and pos)

def is_convex_quad(pts):
    for i in range(4):
        others = [pts[j] for j in range(4) if j != i]
        if point_in_triangle(pts[i], *others):
            return False
    return True

def gen_square(rng):
    return (rng.random(), rng.random())

def gen_triangle(rng):
    # uniform in triangle (0,0),(1,0),(0,1)
    s = math.sqrt(rng.random())
    return (1 - s, s * rng.random())

def gen_disk(rng):
    r = math.sqrt(rng.random())
    t = 2 * math.pi * rng.random()
    return (r * math.cos(t), r * math.sin(t))

def gen_gaussian(rng):
    return (rng.gauss(0, 1), rng.gauss(0, 1))

def gen_shear(rng):
    x, y = rng.random(), rng.random()
    return (x + 0.8 * y, y)

GENS = {"square": gen_square, "triangle": gen_triangle, "disk": gen_disk,
        "gaussian": gen_gaussian, "shear": gen_shear}

def run(seed=20261225, trials=400000):
    rng = random.Random(seed)
    out = {}
    for name, gen in GENS.items():
        hits = sum(1 for _ in range(trials)
                   if is_convex_quad([gen(rng) for _ in range(4)]))
        p = hits / trials
        out[name] = (p, math.sqrt(p * (1 - p) / trials))
    return out

if __name__ == "__main__":
    theory = {"square": 25/36, "triangle": 2/3,
              "disk": 1 - 35/(12 * math.pi**2), "shear": 25/36}
    res = run()
    for name, (p, se) in res.items():
        t = theory.get(name)
        extra = f" theory={t:.6f} diff_se={(p-t)/se:+.2f}" if t else ""
        print(f"{name} p={p:.6f} SE={se:.6f}{extra}")
    print(f"disk_minus_triangle={res['disk'][0]-res['triangle'][0]:.6f}")
    print(f"shear_minus_square={res['shear'][0]-res['square'][0]:.6f}")
    res2 = run(seed=999, trials=100000)
    for name, (p, se) in res2.items():
        print(f"seed2 {name} p={p:.6f} SE={se:.6f}")
