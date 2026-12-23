"""実験012: 初期A数を固定すると集団サイズ依存は消えるか.

実験011 (正則4多数決): p50 は n=101 で 0.686、401 で 0.726、
1601 で 0.739。独立Poisson核モデル exp(-n q) は棄却された。
残った説明候補は2つ:
 (a) 初期率の大域変動 (sd は n=101 で約0.043、1601 で約0.011) が
     遷移を平滑化し、見かけの p50 をずらしている。
 (b) ポケットの侵食過程そのものが n で変わる。

切り分け: 初期A数をちょうど k=round(f*n) に固定して条件付ける。
同一グラフ・同一の U 順位で、iid 条件 A=(U<p) と固定個数条件
(U の小さい順に k 個を A) を対比較する。順位が同じなので、
2条件の差は「個数の変動を取り除いた効果」だけになる。
(a) が主因なら固定個数で p50 の n 依存は消え、遷移幅は
小さい n ほど狭くなる。(b) なら p50 の差は残る。

条件: ランダム4-正則、n=101 (300試行) / 401 (200) / 1601 (80)、
p/f = 0.625..0.80 (0.025刻み)、同期多数決 (近傍+自分、同数維持)、
seed=20261230。辺交換は実験011と同様に辺あたり約25回 (50n回)。
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp005_regular_majority as exp005
from exp005_regular_majority import random_regular, run_majority

SEED = 20261230
D = 4
GRID = [0.625, 0.65, 0.675, 0.70, 0.725, 0.75, 0.775, 0.80]
PLAN = [(101, 300), (401, 200), (1601, 80)]


def crossing(ps, rates, level):
    """Linear-interpolated p where rate crosses level, or None."""
    for (p1, r1), (p2, r2) in zip(zip(ps, rates), zip(ps[1:], rates[1:])):
        if r1 < level <= r2:
            return p1 + (p2 - p1) * (level - r1) / (r2 - r1)
    return None


def ranks(u):
    """pos[i] = rank of u[i] in ascending order (0 = smallest)."""
    order = sorted(range(len(u)), key=u.__getitem__)
    pos = [0] * len(u)
    for rank, i in enumerate(order):
        pos[i] = rank
    return pos


def iid_state(u, p):
    return [1 if x < p else 0 for x in u]


def fixed_state(pos, k):
    return [1 if r < k else 0 for r in pos]


def all_a(adj, state, n):
    final, _step, period = run_majority(adj, state)
    return period == 1 and sum(final) == n


def run_n(n, trials, rng):
    exp005.SWAP_ATTEMPTS = 50 * n
    counts = {"iid": [0] * len(GRID), "fixed": [0] * len(GRID)}
    for _ in range(trials):
        adj = random_regular(n, D, rng)
        u = [rng.random() for _ in range(n)]
        pos = ranks(u)
        for mode in ("iid", "fixed"):
            prev = False
            for idx, p in enumerate(GRID):
                if mode == "iid":
                    state = iid_state(u, p)
                else:
                    state = fixed_state(pos, round(p * n))
                ok = all_a(adj, state, n)
                # Nested coupling: all-A must be monotone in p/f.
                assert ok or not prev, (n, mode, p)
                prev = ok
                counts[mode][idx] += ok
    out = {}
    for mode in ("iid", "fixed"):
        rates = [c / trials for c in counts[mode]]
        p25 = crossing(GRID, rates, 0.25)
        p50 = crossing(GRID, rates, 0.50)
        p75 = crossing(GRID, rates, 0.75)
        width = (p75 - p25) if (p25 is not None and p75 is not None) else None
        out[mode] = (rates, p50, width)
        print(f"n={n} {mode}: rates=" +
              " ".join(f"{p:.3f}:{r:.3f}" for p, r in zip(GRID, rates)) +
              f" p50={p50} width(f75-f25)={width}")
    return out


def main():
    rng = random.Random(SEED)
    results = {}
    for n, trials in PLAN:
        results[n] = run_n(n, trials, rng)
    for mode in ("iid", "fixed"):
        lo = results[101][mode][1]
        hi = results[1601][mode][1]
        if lo is not None and hi is not None:
            print(f"{mode}: p50(1601)-p50(101) = {hi - lo:.4f}")
    for n, _trials in PLAN:
        wi = results[n]["iid"][2]
        wf = results[n]["fixed"][2]
        if wi and wf:
            print(f"n={n}: width ratio fixed/iid = {wf / wi:.4f}")


if __name__ == "__main__":
    main()
