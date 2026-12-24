"""実験013: 損傷の広がりはアトラクタ複雑度を予測するか.

ランダムブールネットワーク (RBN, Kauffman) で、評価軸同士の一致が
母集団の切り取り方の産物かどうか (実験009の潜在変数説) を別基質で試す。

潜在変数の候補は入力数 K。1ステップ損傷の期待 Hamming 距離
lambda (Derrida係数) の平均は 2p(1-p)K = 0.5K (p=0.5) で、
K=1,2,3,4 に対して 0.5, 1.0, 1.5, 2.0。K を混ぜれば lambda と
アトラクタ複雑度は相関するはずだが、K=2 (臨界) 層内ではどうか。
感度は損傷伝播の機構そのものなので、実験009 (バイアス固定で
相関 0.97 -> 0.12) と違って層内でも残る可能性がある。

条件: n=12、K=1..4 各120ネットワーク、seed=20261231 (argv[1] で変更可)。
各ノードは相異なる K 入力を一様に選び (自己入力可)、真理値表の
2^K ビットは iid p=0.5。同期更新。全 4096 状態を列挙し、
アトラクタ数・流域エントロピー・有効アトラクタ数 2^H・
流域重み付き平均周期長を厳密に計算する。lambda は全状態・全フリップ
位置の平均として解析的に計算する (テストで総当たりと照合)。

生成順序: K=1,2,3,4 の順に各120件、単一の rng を逐次消費する。
"""
import math
import random
import sys

N_NODES = 12
KS = [1, 2, 3, 4]
TRIALS = 120
SEED = 20261231


def make_network(n, k, rng):
    """Return (inputs, tables): inputs[i] is a list of k node indices,
    tables[i] has 2^k bits; bit j of the index is inputs[i][j]'s value."""
    inputs = []
    tables = []
    for _ in range(n):
        inputs.append(rng.sample(range(n), k))
        tables.append([rng.randrange(2) for _ in range(1 << k)])
    return inputs, tables


def transition_table(inputs, tables, n):
    """nxt[s] for every state s in [0, 2^n). Bit i of s is node i."""
    nxt = [0] * (1 << n)
    for s in range(1 << n):
        v = 0
        for i in range(n):
            idx = 0
            for j, p in enumerate(inputs[i]):
                idx |= ((s >> p) & 1) << j
            v |= tables[i][idx] << i
        nxt[s] = v
    return nxt


def attractors(nxt):
    """Exact attractors of a functional graph.

    Returns a list of (cycle, basin_size): cycle is the list of states
    on the cycle, basin_size counts all states flowing into it.
    Basin sizes sum to len(nxt)."""
    root = {}          # state -> attractor index
    cycles = []        # list of cycle state lists
    basins = []        # basin size per attractor
    for s in range(len(nxt)):
        if s in root:
            continue
        path = []
        pos = {}
        cur = s
        while cur not in root and cur not in pos:
            pos[cur] = len(path)
            path.append(cur)
            cur = nxt[cur]
        if cur in pos:
            idx = len(cycles)
            cycles.append(path[pos[cur]:])
            basins.append(0)
        else:
            idx = root[cur]
        for state in path:
            root[state] = idx
            basins[idx] += 1
    return list(zip(cycles, basins))


def sensitivity(inputs, tables, n):
    """lambda: expected Hamming distance between nxt(s) and
    nxt(s with one uniformly chosen bit flipped), s uniform.

    Analytic: flipping node j affects exactly the nodes i that take j
    as an input, with probability equal to that function's sensitivity
    to that input averaged over the other inputs."""
    total = 0.0
    for i in range(n):
        table = tables[i]
        k = len(inputs[i])
        for j in range(k):
            flips = sum(1 for x in range(1 << k)
                        if table[x] != table[x ^ (1 << j)])
            total += flips / (1 << k)
    return total / n


def metrics(inputs, tables, n):
    nxt = transition_table(inputs, tables, n)
    atts = attractors(nxt)
    total = 1 << n
    entropy = -sum((b / total) * math.log2(b / total) for _, b in atts)
    weighted_cycle = sum(len(cycle) * b for cycle, b in atts) / total
    return {
        "lambda": sensitivity(inputs, tables, n),
        "n_attr": len(atts),
        "entropy": entropy,
        "effective": 2.0 ** entropy,
        "weighted_cycle": weighted_cycle,
        "max_cycle": max(len(cycle) for cycle, _ in atts),
    }


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            out[order[t]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def median(xs):
    srt = sorted(xs)
    m = len(srt) // 2
    return srt[m] if len(srt) % 2 else (srt[m - 1] + srt[m]) / 2


def quantile(xs, q):
    srt = sorted(xs)
    pos = q * (len(srt) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(srt) - 1)
    return srt[lo] + (srt[hi] - srt[lo]) * (pos - lo)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else SEED
    rng = random.Random(seed)
    by_k = {}
    for k in KS:
        rows = [metrics(*make_network(N_NODES, k, rng), N_NODES)
                for _ in range(TRIALS)]
        by_k[k] = rows
        lam = [r["lambda"] for r in rows]
        na = [r["n_attr"] for r in rows]
        wc = [r["weighted_cycle"] for r in rows]
        eff_ratio = [r["effective"] / r["n_attr"] for r in rows]
        within = spearman(lam, [math.log2(x) for x in na])
        print(f"K={k}: lambda mean={sum(lam)/len(lam):.3f} "
              f"sd={(sum((x-sum(lam)/len(lam))**2 for x in lam)/len(lam))**0.5:.3f} "
              f"n_attr median={median(na)} "
              f"IQR=[{quantile(na,0.25):.1f},{quantile(na,0.75):.1f}] "
              f"weighted_cycle median={median(wc):.2f} "
              f"IQR=[{quantile(wc,0.25):.2f},{quantile(wc,0.75):.2f}] "
              f"max_cycle median={median([r['max_cycle'] for r in rows])} "
              f"eff/attr median={median(eff_ratio):.3f} "
              f"spearman_within(lambda,log2 n_attr)={within:.3f}")
    pooled = [r for k in KS for r in by_k[k]]
    pooled_corr = spearman([r["lambda"] for r in pooled],
                           [math.log2(r["n_attr"]) for r in pooled])
    print(f"pooled spearman(lambda, log2 n_attr) = {pooled_corr:.3f} "
          f"(n={len(pooled)}, approx SE {1/math.sqrt(len(pooled)-3):.3f})")
    k2 = by_k[2]
    print(f"K=2 within spearman = "
          f"{spearman([r['lambda'] for r in k2], [math.log2(r['n_attr']) for r in k2]):.3f} "
          f"(n={len(k2)}, approx SE {1/math.sqrt(len(k2)-3):.3f})")
    print(f"K=2 within spearman(lambda, weighted_cycle) = "
          f"{spearman([r['lambda'] for r in k2], [r['weighted_cycle'] for r in k2]):.3f}")
    print(f"pooled spearman(lambda, weighted_cycle) = "
          f"{spearman([r['lambda'] for r in pooled], [r['weighted_cycle'] for r in pooled]):.3f}")
    ratio = (median([r["weighted_cycle"] for r in by_k[4]])
             / median([r["weighted_cycle"] for r in by_k[2]]))
    print(f"weighted_cycle median ratio K=4/K=2 = {ratio:.3f}")
    print(f"K=3 eff/attr median = "
          f"{median([r['effective']/r['n_attr'] for r in by_k[3]]):.3f}")


if __name__ == "__main__":
    main()
