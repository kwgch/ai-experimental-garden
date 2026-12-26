"""exp205: P(random triangle is acute) by domain.
Centre check: 3 vertices, area-uniform sampling uses r=sqrt(U) (area element
r dr dtheta); indicator mean = probability, SE = sqrt(p(1-p)/N); no heavy
tail (bounded indicator), mean is the right summary.
Acute iff all three vertex dot products > 0.
"""
import sys
import numpy as np

def is_acute(pts):
    """pts: (..., 3, 2) array. Returns boolean array (...)."""
    a, b, c = pts[..., 0, :], pts[..., 1, :], pts[..., 2, :]
    d1 = np.sum((b - a) * (c - a), axis=-1)
    d2 = np.sum((a - b) * (c - b), axis=-1)
    d3 = np.sum((a - c) * (b - c), axis=-1)
    return (d1 > 0) & (d2 > 0) & (d3 > 0)

def sample(rng, domain, n):
    """Return (n, 3, 2) points in the named domain."""
    if domain == "circle_circumference":
        th = rng.uniform(0, 2 * np.pi, (n, 3))
        return np.stack([np.cos(th), np.sin(th)], axis=-1)
    if domain in ("disk_area", "disk_r_uniform"):
        th = rng.uniform(0, 2 * np.pi, (n, 3))
        u = rng.random((n, 3))
        r = np.sqrt(u) if domain == "disk_area" else u
        return np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)
    if domain == "square":
        return rng.random((n, 3, 2))
    if domain == "rectangle_2x1":
        p = rng.random((n, 3, 2)); p[..., 0] *= 2.0
        return p
    if domain == "gaussian":
        return rng.standard_normal((n, 3, 2))
    if domain == "equilateral":
        # barycentric: sqrt trick for area-uniform in triangle
        u = rng.random((n, 3)); v = rng.random((n, 3))
        su = np.sqrt(u)
        w0, w1, w2 = 1 - su, su * (1 - v), su * v
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
        w = np.stack([w0, w1, w2], axis=-1)  # (n,3,3)
        return w @ verts
    raise ValueError(domain)

DOMAINS = ["circle_circumference", "disk_area", "square", "gaussian",
           "rectangle_2x1", "equilateral", "disk_r_uniform"]

def run(seed=205, scale=1.0):
    n = max(2000, int(200000 * scale))
    rng = np.random.default_rng(seed)
    results = {}
    for dom in DOMAINS:
        p = float(is_acute(sample(rng, dom, n)).mean())
        se = float(np.sqrt(p * (1 - p) / n))
        results[dom] = p
        print(f"{dom}: n={n} p_acute={p:.5f} se={se:.5f}", flush=True)
    # second-seed check on headline domains
    rng2 = np.random.default_rng(seed + 1000)
    for dom in ("disk_area", "square"):
        p = float(is_acute(sample(rng2, dom, n)).mean())
        print(f"{dom}_seed2: p_acute={p:.5f} diff={p - results[dom]:+.5f}", flush=True)
    vals = [results[d] for d in DOMAINS[:6]]
    print(f"max_minus_min_six_domains={max(vals) - min(vals):.5f}")
    print(f"disk_r_uniform_minus_disk_area={results['disk_r_uniform'] - results['disk_area']:+.5f}")
    print(f"square_minus_rectangle={results['square'] - results['rectangle_2x1']:+.5f}")

if __name__ == "__main__":
    run(scale=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
