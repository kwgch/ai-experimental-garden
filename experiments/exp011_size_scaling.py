"""実験011: 全員一致の閾値は集団サイズで動くか.

実験008 (n=401, 正則4): 全A率は p=0.65で0.095、0.70で0.340、
0.75で0.665、0.80で0.880、p50=0.725。平均最終A率は0.999でも
小ポケットが残った。全員一致は平均ではなく極値(最小安定核の出現)が
決めるらしい、というのが実験008の読み。

その読みが正しければ、ポケット核は場所ごとに独立に発生するので
全A率 = exp(-n q(p)) となり、nを4倍にすると全A率は4乗に落ち、
p50は右へずれる。逆に平均場+初期率の二項変動だけなら、p50は
nに依らず、遷移の急峻さだけが変わるはず。

条件: ランダム4-正則、入れ子結合(U固定、A=(U<p))でpをスイープ、
同期多数決(近傍+自分、同数維持)、seed=20261229。
n=101 (300試行, p=0.50..0.80) / 401 (200試行, p=0.55..0.85) /
1601 (100試行, p=0.65..0.90)。
グラフ生成の辺交換は辺あたり約25回に揃える: 辺数 m=2n なので
SWAP_ATTEMPTS=50n (n=401では実験005/008の20000とほぼ同じ)。
これを揃えないと、大きいnほどcirculantの残存が強くなり、
nスケーリングと生成器の混合不足が混ざる。
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp005_regular_majority as exp005
from exp008_initial_rate_threshold import p50, sweep

SEED = 20261229
D = 4
PLAN = [
    # (n, trials, p grid)
    (101, 300, [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]),
    (401, 200, [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]),
    (1601, 100, [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]),
]


def q_estimate(rate, n):
    """Per-node pocket-nucleus density implied by exp(-n q) = rate."""
    if rate <= 0.0:
        return math.inf
    if rate >= 1.0:
        return 0.0
    return -math.log(rate) / n


def main():
    rng = random.Random(SEED)
    p50s = {}
    for n, trials, ps in PLAN:
        exp005.SWAP_ATTEMPTS = 50 * n
        res = sweep(D, ps, trials, rng, n=n)
        rates = []
        for p in ps:
            all_a, mixed, other, mean_rate = res[p]
            rate = all_a / trials
            rates.append(rate)
            print(f"n={n} p={p:.2f}: all_a={all_a}/{trials} "
                  f"({rate:.3f}) mixed_fixed={mixed} "
                  f"cycle/other={other} mean_final_A={mean_rate:.3f} "
                  f"q={q_estimate(rate, n):.6f}")
        p50s[n] = p50(ps, rates)
        print(f"n={n}: interpolated p50 = {p50s[n]}")
    if p50s[101] is not None and p50s[1601] is not None:
        print(f"p50(1601)-p50(101) = {p50s[1601] - p50s[101]:.4f}")


if __name__ == "__main__":
    main()
