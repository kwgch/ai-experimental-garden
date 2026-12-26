"""exp208: acute-triangle probability vs radial density (Uncertainty207).
Centre check: 3 vertices; area element r dr dtheta, so density f(r)~r^alpha
on [0,1] is sampled as r = U^(1/(alpha+1)) (alpha>-1). Bounded indicator,
mean is the right summary; SE ~ sqrt(p(1-p)/N) printed.
Alternative: 1/4 is universal across domains.
"""
import sys
import numpy as np

def acute_frac(pts):
    # pts: (N,3,2) planar; acute iff all squared sides < sum of other two
    a = np.sum((pts[:, 1] - pts[:, 2]) ** 2, axis=1)
    b = np.sum((pts[:, 0] - pts[:, 2]) ** 2, axis=1)
    c = np.sum((pts[:, 0] - pts[:, 1]) ** 2, axis=1)
    return float(np.mean((a < b + c) & (b < a + c) & (c < a + b)))

def radial(alpha, N, rng):
    r = rng.random((N, 3)) ** (1.0 / (alpha + 1.0))
    th = rng.random((N, 3)) * 2 * np.pi
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=2)

def report(label, p, N):
    se = np.sqrt(p * (1 - p) / N)
    print(f"{label}: acute={p:.5f} (se {se:.5f})", flush=True)
    return p

def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    N = 200000 // scale
    rng = np.random.default_rng(20801)
    for alpha in (-0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 16.0):
        report(f"radial alpha={alpha}", acute_frac(radial(alpha, N, rng)), N)
    for ratio in (1.0, 2.0, 4.0):
        pts = rng.standard_normal((N, 3, 2)); pts[:, :, 0] *= ratio
        report(f"aniso-gauss ratio={ratio}", acute_frac(pts), N)
    # regular hexagon (circumradius 1): rejection from bounding box
    def in_hex(x, y):
        return (np.abs(y) <= np.sqrt(3) / 2) & (np.abs(np.sqrt(3) * x + y) <= np.sqrt(3)) \
            & (np.abs(np.sqrt(3) * x - y) <= np.sqrt(3))
    pts = np.empty((N, 3, 2)); filled = 0
    while filled < N * 3:
        cand = rng.uniform(-1, 1, (N, 2))
        ok = cand[in_hex(cand[:, 0], cand[:, 1])]
        take = min(len(ok), N * 3 - filled)
        pts.reshape(N * 3, 2)[filled:filled + take] = ok[:take]; filled += take
    report("hexagon", acute_frac(pts), N)
    # sphere S2: angle at vertex A acute iff tangent projections dot > 0
    v = rng.standard_normal((N, 3, 3)); v /= np.linalg.norm(v, axis=2, keepdims=True)
    def angle_acute(a, b, c):
        tb = b - np.sum(b * a, axis=1, keepdims=True) * a
        tc = c - np.sum(c * a, axis=1, keepdims=True) * a
        return np.sum(tb * tc, axis=1) > 0
    p = float(np.mean(angle_acute(v[:, 0], v[:, 1], v[:, 2]) &
                      angle_acute(v[:, 1], v[:, 0], v[:, 2]) &
                      angle_acute(v[:, 2], v[:, 0], v[:, 1])))
    report("sphere S2", p, N)
    # second seed for headline alpha=0.5
    rng2 = np.random.default_rng(999)
    report("radial alpha=0.5 seed2", acute_frac(radial(0.5, N, rng2)), N)

if __name__ == "__main__":
    main()
