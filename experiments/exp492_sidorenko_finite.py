"""exp492 (follow-up to 491): generic perturbations and finite graphs.

(a) Non-regular perturbation (mean zero, g != 0): coeff2 of the Sidorenko
    ratio should be W2*E[g^2]/c^2 with W2 = sum_v C(deg v, 2) (wedge count).
(b) Exhaustive n=6 graphs with edge density p in [0.25, 0.65]: minimum and
    median Sidorenko ratio t(H,G)/p^e per H, and the edge count of the
    argmin graph.  Controls C4/C6/K23/P5 have ratio >= 1 by known
    Sidorenko; theta224/theta135/K33e are the candidates from exp491.
"""
import math
import random
import statistics
import sys

HS = ["C4", "C6", "K23", "theta224", "theta135", "K33e", "P5"]
W2 = {"C4": 4, "C6": 6, "K23": 9, "theta224": 11, "theta135": 12,
      "K33e": 14, "P5": 3}
EDGES_H = {"C4": 4, "C6": 6, "K23": 6, "theta224": 8, "theta135": 9,
           "K33e": 8, "P5": 4}
VERTS_H = {"C4": 4, "C6": 6, "K23": 5, "theta224": 7, "theta135": 8,
           "K33e": 6, "P5": 5}

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from exp491_sidorenko_local import poly_coeffs  # noqa: E402


def generic_part(nseed):
    c = 0.5
    rel = {h: [] for h in HS}
    for seed in range(nseed):
        rng = random.Random(493000 + seed)
        k = 5
        F = [[0.0] * k for _ in range(k)]
        for i in range(k):
            for j in range(i, k):
                F[i][j] = F[j][i] = rng.uniform(-1, 1)
        m = sum(sum(row) for row in F) / (k * k)
        F = [[v - m for v in row] for row in F]
        s = max(abs(v) for row in F for v in row)
        F = [[v / s for v in row] for row in F]
        g = [sum(row) / k for row in F]
        G = sum(v * v for v in g) / k
        co = poly_coeffs(F, c, 0.35)
        for h in HS:
            pred = W2[h] * G / c ** 2
            rel[h].append(co[h][2] / pred)
    for h in HS:
        print(f"generic {h}: coeff2/(W2*G/c2) mean={statistics.mean(rel[h]):.4f} "
              f"min={min(rel[h]):.4f} max={max(rel[h]):.4f}")


def hom_counts(adj):
    """Homomorphism counts hom(H,G) for n=len(adj), adj = neighbour bitmasks."""
    n = len(adj)
    A = [[1 if (adj[i] >> j) & 1 else 0 for j in range(n)] for i in range(n)]
    C = [[bin(adj[i] & adj[j]).count("1") for j in range(n)] for i in range(n)]

    def mul(X, Y):
        Yt = list(zip(*Y))
        return [[sum(a * b for a, b in zip(row, col)) for col in Yt]
                for row in X]

    A3 = mul(A, C)
    A4 = mul(C, C)
    A5 = mul(A3, C)
    out = {}
    out["C4"] = sum(v * v for row in C for v in row)
    out["C6"] = sum(v * v for row in A3 for v in row)
    out["K23"] = sum(v ** 3 for row in C for v in row)
    out["theta224"] = sum(C[i][j] ** 2 * A4[i][j]
                          for i in range(n) for j in range(n))
    out["theta135"] = sum(A[i][j] * A3[i][j] * A5[i][j]
                          for i in range(n) for j in range(n))
    tot = 0
    for x1 in range(n):
        for x2 in range(n):
            c2 = C[x1][x2]
            for x3 in range(n):
                c3 = bin(adj[x1] & adj[x2] & adj[x3]).count("1")
                tot += c3 * c3 * c2
    out["K33e"] = tot
    out["P5"] = sum(v for row in A4 for v in row)
    return out


def finite_part():
    n = 6
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    ratios = {h: [] for h in HS}
    best = {h: (1e18, None, None) for h in HS}
    ngraph = 0
    for mask in range(1 << len(pairs)):
        m = bin(mask).count("1")
        p = 2 * m / (n * n)
        if not (0.25 <= p <= 0.65):
            continue
        ngraph += 1
        adj = [0] * n
        for idx, (i, j) in enumerate(pairs):
            if (mask >> idx) & 1:
                adj[i] |= 1 << j
                adj[j] |= 1 << i
        hom = hom_counts(adj)
        for h in HS:
            r = (hom[h] / n ** VERTS_H[h]) / p ** EDGES_H[h]
            ratios[h].append(r)
            if r < best[h][0]:
                best[h] = (r, m, mask)
    print(f"graphs={ngraph}")
    for h in HS:
        r, m, mask = best[h]
        print(f"finite {h}: min={r:.6f} argmin_m={m} mask={mask} "
              f"median={statistics.median(ratios[h]):.4f} "
              f"mean={statistics.mean(ratios[h]):.4f}")


def main():
    smoke = "smoke" in sys.argv
    generic_part(5 if smoke else 100)
    if not smoke:
        finite_part()


if __name__ == "__main__":
    main()
