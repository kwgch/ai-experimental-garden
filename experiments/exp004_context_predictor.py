"""Exp004: Is the separation of evaluation axes an artifact of a weak predictor?

Same setup as exp002 (elementary CA, all 256 rules, width=128, steps=128,
seed=42 random init, periodic). The prediction-error axis is recomputed with
a stronger predictor: cell(t+1, i) from its left+right neighbours at time t
(centre excluded; 4 contexts, in-sample majority). Shift rules (source is
left or right) and XOR rules (left xor right) become perfectly predictable,
so if exp002's separation was predictor weakness, the Spearman correlation
with incompressibility should rise above exp002's 0.804 and the top-20
overlap above 10/20.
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
        grid.append([
            (rule >> ((prev[i - 1] << 2) | (prev[i] << 1) | prev[(i + 1) % W])) & 1
            for i in range(W)
        ])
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

    above = [[0, 0], [0, 0]]            # counts[above][below]
    skip = [[0, 0] for _ in range(4)]   # counts[(left<<1)|right][below]
    for t in range(T - 1):
        row, nxt = grid[t], grid[t + 1]
        for i in range(W):
            above[row[i]][nxt[i]] += 1
            skip[(row[i - 1] << 1) | row[(i + 1) % W]][nxt[i]] += 1
    n = (T - 1) * W
    err_above = sum(min(c) for c in above) / n
    err_skip = sum(min(c) for c in skip) / n
    return incomp, err_above, err_skip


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
        incomp, err_above, err_skip = metrics(run_rule(rule))
        rows.append((rule, incomp, err_above, err_skip))

    incomp = [r[1] for r in rows]
    above = [r[2] for r in rows]
    skip = [r[3] for r in rows]
    print(f"spearman(incomp, err_above) = {spearman(incomp, above):.4f}  (exp002 replication)")
    print(f"spearman(incomp, err_skip)  = {spearman(incomp, skip):.4f}")

    top_incomp = {r[0] for r in sorted(rows, key=lambda r: -r[1])[:20]}
    top_above = {r[0] for r in sorted(rows, key=lambda r: -r[2])[:20]}
    top_skip = {r[0] for r in sorted(rows, key=lambda r: -r[3])[:20]}
    print("overlap incomp/above top20:", len(top_incomp & top_above), "/20")
    print("overlap incomp/skip  top20:", len(top_incomp & top_skip), "/20")
    print("top20 skip:", sorted(top_skip))

    decoupled = [(r[0], round(r[3], 3), round(r[1], 3))
                 for r in rows if r[3] > 0.4 and r[1] < 0.3]
    print(f"decoupled (err_skip>0.4, incomp<0.3): {len(decoupled)}", decoupled)

    for rule in (30, 51, 90, 105, 110, 150, 170, 240):
        r = rows[rule]
        print(f"rule {rule:3d}: incomp={r[1]:.3f} err_above={r[2]:.3f} err_skip={r[3]:.3f}")

    # Exploratory (post-hoc): correlation within the chaotic side, as in exp002.
    sub = [r for r in rows if r[1] > 0.7]
    print(f"exploratory spearman(incomp, err_skip) within incomp>0.7 "
          f"(n={len(sub)}): {spearman([r[1] for r in sub], [r[3] for r in sub]):.4f}")
    sub = [r for r in rows if r[1] < 0.3]
    print(f"exploratory spearman(incomp, err_skip) within incomp<0.3 "
          f"(n={len(sub)}): {spearman([r[1] for r in sub], [r[3] for r in sub]):.4f}")


if __name__ == "__main__":
    main()
