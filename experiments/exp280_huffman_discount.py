"""exp280 (follow-up, Uncertainty280): how the Huffman mismatch discount
D = H + KL - L grows with design alpha and symbol count; comb-tree limit.
Deterministic, no sampling noise."""
import heapq, sys
from math import comb, log2

def huffman_lengths(probs):
    heap = [(pr, i, [i]) for i, pr in enumerate(probs)]
    heapq.heapify(heap)
    depth = [0] * len(probs)
    uid = len(probs)
    if len(probs) == 1:
        return [0]
    while len(heap) > 1:
        p1, _, s1 = heapq.heappop(heap)
        p2, _, s2 = heapq.heappop(heap)
        for i in s1 + s2:
            depth[i] += 1
        heapq.heappush(heap, (p1 + p2, uid, s1 + s2))
        uid += 1
    return depth

def zipf(alpha, m):
    w = [(i + 1) ** -alpha for i in range(m)]
    s = sum(w)
    return [x / s for x in w]

def discount(m, design_alpha, true_alpha=1.0):
    true = zipf(true_alpha, m)
    des = zipf(design_alpha, m)
    lens = huffman_lengths(des)
    L = sum(t * l for t, l in zip(true, lens))
    cross = -sum(t * log2(d) for t, d in zip(true, des))  # H + KL
    H = -sum(t * log2(t) for t in true)
    return {"m": m, "alpha": design_alpha, "H": H, "cross": cross, "L": L,
            "D": cross - L, "maxlen": max(lens), "lens_head": lens[:8]}

def huffman_cost_grouped(groups):
    heap = [(p, c) for p, c in groups if c > 0 and p > 0]
    heapq.heapify(heap)
    total = sum(c for _, c in heap)
    cost = 0.0
    if total <= 1:
        return 0.0
    while total > 1:
        p, c = heapq.heappop(heap)
        if c >= 2:
            pairs = c // 2
            if total == 2 and c == 2:
                cost += 2 * p
                total = 1
                break
            cost += pairs * 2 * p
            heapq.heappush(heap, (2 * p, pairs))
            total -= pairs
            if c % 2:
                heapq.heappush(heap, (p, 1))
        else:
            p2, c2 = heapq.heappop(heap)
            cost += p + p2
            heapq.heappush(heap, (p + p2, 1))
            total -= 1
            if c2 > 1:
                heapq.heappush(heap, (p2, c2 - 1))
    return cost

def block_redundancy(p, B):
    groups = [((p ** k) * ((1 - p) ** (B - k)), comb(B, k)) for k in range(B + 1)]
    H = -p * log2(p) - (1 - p) * log2(1 - p)
    return huffman_cost_grouped(groups) / B - H

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    alphas = [0, 1, 3] if smoke else [-6, -3, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10]
    for a in alphas:
        r = discount(16, a)
        print(f"m16 alpha={a}: H={r['H']:.4f} cross={r['cross']:.4f} L={r['L']:.4f} "
              f"D={r['D']:.4f} maxlen={r['maxlen']} lens={r['lens_head']}", flush=True)
    for m in ([16, 64] if smoke else [16, 32, 64, 128, 256, 1024]):
        for a in [2, 3, 6]:
            r = discount(m, a)
            print(f"m{m} alpha={a}: cross={r['cross']:.4f} L={r['L']:.4f} D={r['D']:.4f} "
                  f"maxlen={r['maxlen']}", flush=True)
    # comb limit L for m=16 (lengths 1..15,15)
    true = zipf(1.0, 16)
    comb_L = sum(t * min(i + 1, 15) for i, t in enumerate(true))
    print("m16 comb L =", round(comb_L, 4), flush=True)
    # block redundancy scan p=0.1
    Bs = list(range(1, 13)) if smoke else list(range(1, 25))
    rs = {B: block_redundancy(0.1, B) for B in Bs}
    print("block r(p=0.1):", {B: round(v, 5) for B, v in rs.items()}, flush=True)
    inc = [B for B in Bs[1:] if B >= 8 and rs[B] > rs[B - 1]]
    print("increases in B>=8 at B =", inc, "r24 =", rs.get(24), flush=True)
