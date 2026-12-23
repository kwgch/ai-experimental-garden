"""Exp002: Are prediction-error, incompressibility, and entropy distinct
evaluation axes? Elementary CA, all 256 rules.

Metrics per rule (width=128, steps=128, seed=42 random init, periodic):
- incompressibility: len(zlib(packed spacetime bits)) / len(packed)
- pred_error_above: error of best predictor of cell(t+1) from cell(t) above only
- density entropy: H(mean density)
"""
import math
import random
import zlib

W, T, SEED = 128, 128, 42


def run_rule(rule):
    rng = random.Random(SEED)
    row = [rng.randrange(2) for _ in range(W)]
    grid = [row]
    for _ in range(T - 1):
        prev = grid[-1]
        nxt = []
        for i in range(W):
            idx = (prev[i - 1] << 2) | (prev[i] << 1) | prev[(i + 1) % W]
            nxt.append((rule >> idx) & 1)
        grid.append(nxt)
    return grid


def metrics(grid):
    flat = [c for row in grid for c in row]
    packed = bytearray()
    for i in range(0, len(flat), 8):
        b = 0
        for j, c in enumerate(flat[i:i + 8]):
            b |= c << (7 - j)
        packed.append(b)
    incomp = len(zlib.compress(bytes(packed), 9)) / len(packed)
    # best above-only predictor: for above in {0,1} predict majority of below
    counts = [[0, 0], [0, 0]]  # counts[above][below]
    for t in range(T - 1):
        for i in range(W):
            counts[grid[t][i]][grid[t + 1][i]] += 1
    errors = sum(min(c) for c in counts)
    pred_err = errors / ((T - 1) * W)
    p = sum(flat) / len(flat)
    entropy = 0.0 if p in (0.0, 1.0) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    return incomp, pred_err, entropy, p


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den


def main():
    rows = []
    for rule in range(256):
        incomp, pred_err, ent, p = metrics(run_rule(rule))
        rows.append((rule, incomp, pred_err, ent, p))

    incomp = [r[1] for r in rows]
    pred = [r[2] for r in rows]
    ent = [r[3] for r in rows]
    print(f"spearman(incomp, pred_err) = {spearman(incomp, pred):.4f}")
    print(f"spearman(incomp, entropy)  = {spearman(incomp, ent):.4f}")
    print(f"spearman(pred_err, entropy)= {spearman(pred, ent):.4f}")

    top_incomp = [r[0] for r in sorted(rows, key=lambda r: -r[1])[:20]]
    top_pred = [r[0] for r in sorted(rows, key=lambda r: -r[2])[:20]]
    top_ent = [r[0] for r in sorted(rows, key=lambda r: -r[3])[:20]]
    print("top20 incomp :", top_incomp)
    print("top20 pred   :", top_pred)
    print("top20 entropy:", top_ent)
    print("overlap incomp∩pred   :", len(set(top_incomp) & set(top_pred)), "/20")
    print("overlap incomp∩entropy:", len(set(top_incomp) & set(top_ent)), "/20")

    for rule in (30, 90, 110, 54, 170, 240):
        r = rows[rule]
        rank_incomp = 1 + sum(1 for x in incomp if x > r[1])
        rank_pred = 1 + sum(1 for x in pred if x > r[2])
        print(f"rule {rule:3d}: incomp={r[1]:.3f} (rank {rank_incomp}) "
              f"pred_err={r[2]:.3f} (rank {rank_pred}) entropy={r[3]:.3f} density={r[4]:.3f}")

    # Decoupling showcase: high pred error but compressible (transport-like)
    dec = sorted(rows, key=lambda r: -(r[2] - r[1]))[:10]
    print("most decoupled (pred_err - incomp):",
          [(r[0], round(r[2], 3), round(r[1], 3)) for r in dec])
    # Intermediate band: how many rules sit in incomp 0.3-0.7?
    mid = [r[0] for r in rows if 0.3 <= r[1] <= 0.7]
    print(f"rules with incomp in [0.3,0.7]: {len(mid)}")

    # Exploratory (post-hoc, no prediction recorded): is the overall
    # correlation inflated by a bimodal ordered/chaotic split?
    for lo, hi, label in [(0.7, 9, "incomp>0.7"), (0.0, 0.3, "incomp<0.3")]:
        sub = [r for r in rows if lo < r[1] < hi] if lo else [r for r in rows if r[1] < hi]
        if len(sub) > 3:
            print(f"exploratory spearman(incomp,pred) within {label} "
                  f"(n={len(sub)}): {spearman([r[1] for r in sub], [r[2] for r in sub]):.4f}")


if __name__ == "__main__":
    main()
