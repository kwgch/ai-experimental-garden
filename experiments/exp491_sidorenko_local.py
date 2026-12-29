"""exp491 (theme 9): Sidorenko ratio near the constant graphon.

W = c + eps*f, f a step kernel with zero row means (regular perturbation),
p = t(K2,W) = c.  Ratio R(eps) = t(H,W)/c^e is a polynomial in eps.
Edge-subset expansion: coeff_m = sum over m-edge subsets S of
E[prod_{e in S} f_e]/c^m.  Subsets with a leaf or a disjoint edge vanish
when g(x)=E_y f(x,y)=0, so coeff 2,3,5 should vanish, coeff4 should be
(#C4 subgraphs)*tr(f^4)/c^4, and coeff6 should be decided by C6 cycles
plus, for K23-type subsets, the sign-indefinite E[(f^2)^3] term.
Controls: C4, C6, K23, P5 (Sidorenko known / tree).  Candidates:
theta224, theta135, K33 minus an edge.
"""
import math
import random
import sys

HS = ["C4", "C6", "K23", "theta224", "theta135", "K33e", "P5"]
NC4 = {"C4": 1, "C6": 0, "K23": 3, "theta224": 1, "theta135": 1,
       "K33e": 5, "P5": 0}
EDGES = {"C4": 4, "C6": 6, "K23": 6, "theta224": 8, "theta135": 9,
         "K33e": 8, "P5": 4}


def matmul(A, B):
    n = len(A)
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def ratios(W, c):
    """R_H = t(H,W)/c^e for all H, W a k x k step-graphon matrix."""
    k = len(W)
    A = [[w / k for w in row] for row in W]          # kernel matrix
    A2 = matmul(A, A)
    A3 = matmul(A2, A)
    A4 = matmul(A2, A2)
    A5 = matmul(A4, A)
    out = {}
    out["C4"] = sum(A4[i][i] for i in range(k)) / c ** 4
    out["C6"] = sum(v * v for row in A3 for v in row) / c ** 6
    out["K23"] = k * sum(v ** 3 for row in A2 for v in row) / c ** 6
    out["theta224"] = k * sum(A2[i][j] ** 2 * A4[i][j]
                              for i in range(k) for j in range(k)) / c ** 8
    out["theta135"] = k * sum(A[i][j] * A3[i][j] * A5[i][j]
                              for i in range(k) for j in range(k)) / c ** 9
    tot = 0.0
    for x1 in range(k):
        for x2 in range(k):
            c2 = A2[x1][x2]
            for x3 in range(k):
                c3 = sum(A[x1][y] * A[x2][y] * A[x3][y] for y in range(k))
                tot += c3 * c3 * c2
    out["K33e"] = k * k * tot / c ** 8
    out["P5"] = sum(v for row in A4 for v in row) / k / c ** 4
    return out


def solve(M, b):
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(M)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col]:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def poly_coeffs(F, c, scale):
    """Coefficients of R(eps) for all H via 10 Chebyshev nodes."""
    k = len(F)
    nodes = [scale * math.cos(math.pi * (2 * j + 1) / 20) for j in range(10)]
    vals = {h: [] for h in HS}
    for eps in nodes:
        W = [[c + eps * F[i][j] for j in range(k)] for i in range(k)]
        r = ratios(W, c)
        for h in HS:
            vals[h].append(r[h])
    # Vandermonde in x = eps/scale
    V = [[(eps / scale) ** m for m in range(10)] for eps in nodes]
    coeffs = {}
    for h in HS:
        cx = solve(V, vals[h])
        coeffs[h] = [cx[m] / scale ** m for m in range(10)]
    return coeffs


def random_regular(rng, k):
    F = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            F[i][j] = F[j][i] = rng.uniform(-1, 1)
    r = [sum(row) / k for row in F]
    m = sum(r) / k
    F = [[F[i][j] - r[i] - r[j] + m for j in range(k)] for i in range(k)]
    s = max(abs(v) for row in F for v in row)
    return [[v / s for v in row] for row in F]


def trace_pow(F, p):
    k = len(F)
    K = [[v / k for v in row] for row in F]          # kernel matrix
    P = K
    for _ in range(p - 1):
        P = matmul(P, K)
    return sum(P[i][i] for i in range(k))


def e_f2_cubed(F):
    k = len(F)
    K = [[v / k for v in row] for row in F]
    K2 = matmul(K, K)
    # (f^2)(x_i,x_j) = sum_l F_il F_jl / k = k * (K^2)_ij
    return k ** 3 * sum(v ** 3 for row in K2 for v in row) / (k * k)


def main():
    smoke = "smoke" in sys.argv
    nseed = 10 if smoke else 200
    c = 0.5
    max_c235 = 0.0
    coeff4_ratio = {h: [] for h in HS}
    coeff4_abs0 = 0.0
    coeff6_ratio = {h: [] for h in HS}
    coeff6_neg = {h: 0 for h in HS}
    coeff6_min = {h: 1e9 for h in HS}
    decomp_err = 0.0
    coeff4_c03_ratio = []
    for seed in range(nseed):
        rng = random.Random(491000 + seed)
        F = random_regular(rng, 5)
        co = poly_coeffs(F, c, 0.35)
        tr4 = trace_pow(F, 4)
        tr6 = trace_pow(F, 6)
        ef2 = e_f2_cubed(F)
        for h in HS:
            max_c235 = max(max_c235, abs(co[h][2]), abs(co[h][3]),
                           abs(co[h][5]))
            if NC4[h]:
                coeff4_ratio[h].append(co[h][4] / (tr4 / c ** 4))
            else:
                coeff4_abs0 = max(coeff4_abs0, abs(co[h][4]))
            coeff6_ratio[h].append(co[h][6] / (tr6 / c ** 6))
            if co[h][6] < 0:
                coeff6_neg[h] += 1
            coeff6_min[h] = min(coeff6_min[h], co[h][6])
        decomp_err = max(decomp_err,
                         abs(co["K33e"][6] - (2 * tr6 + 2 * ef2) / c ** 6),
                         abs(co["K23"][6] - ef2 / c ** 6))
        if seed < 50:
            co03 = poly_coeffs(F, 0.3, 0.2)
            coeff4_c03_ratio.append(co03["K33e"][4] / co["K33e"][4])
    print(f"seeds={nseed} max|coeff2,3,5|={max_c235:.3e} "
          f"max|coeff4|(nC4=0)={coeff4_abs0:.3e} decomp_err={decomp_err:.3e}")
    for h in HS:
        r4 = coeff4_ratio[h]
        r6 = coeff6_ratio[h]
        print(f"{h}: coeff4/(trf4/c4) mean={sum(r4)/len(r4) if r4 else 0:.4f} "
              f"nC4={NC4[h]} coeff6/(trf6/c6) mean={sum(r6)/len(r6):.4f} "
              f"min={min(r6):.4f} max={max(r6):.4f} "
              f"negfrac={coeff6_neg[h]/nseed:.3f} coeff6min={coeff6_min[h]:.4f}")
    print(f"coeff4 c0.3/c0.5 mean={sum(coeff4_c03_ratio)/len(coeff4_c03_ratio):.4f} "
          f"pred={(0.5/0.3)**4:.4f}")
    # k=4 robustness
    errs = []
    for seed in range(10 if smoke else 50):
        rng = random.Random(492000 + seed)
        F = random_regular(rng, 4)
        co = poly_coeffs(F, c, 0.35)
        tr4 = trace_pow(F, 4)
        for h in HS:
            if NC4[h]:
                errs.append(abs(co[h][4] / (tr4 / c ** 4) - NC4[h]) / NC4[h])
    print(f"k4 coeff4 formula max rel err={max(errs):.3e}")
    # sign perturbation
    F = [[1.0, -1.0], [-1.0, 1.0]]
    for eps in (0.35, -0.35):
        W = [[c + eps * F[i][j] for j in range(2)] for i in range(2)]
        r = ratios(W, c)
        print(f"sign eps={eps:+.2f} " +
              " ".join(f"{h}={r[h]:.6f}" for h in HS))


if __name__ == "__main__":
    main()
