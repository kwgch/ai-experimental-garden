"""実験008: 正則4の全員一致は初期率いくつで立ち上がるか.

実験005: 初期A率0.55で正則4は全A 0/300、正則6は201/300。
次数軸の閾値(実験003: ER 6〜10)に対し、初期率軸ではどこで立ち上がるか。

入れ子結合: グラフとノードごとの一様乱数Uを固定し、A=(U<p) とする。
pを上げると初期配置は成分ごとに単調に増え、多数決写像も単調なので、
全A到達はpについて単調でなければならない(内部不変条件として検査)。
同一グラフ・同一Uでpを振るので、p間の比較からグラフと初期配置の
ばらつきが消える。

条件: n=401, ランダム正則 d=4 (p=0.55..0.80) / d=6 (p=0.55..0.65),
各200試行, 同期多数決(近傍+自分、同数維持), seed=20261226.
グラフ生成と多数決は実験005の実装を再利用する。
"""
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp005_regular_majority import random_regular, run_majority

N = 401
TRIALS = 200
SEED = 20261226
P_GRID = {4: [0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
          6: [0.55, 0.60, 0.65]}


def sweep(d, ps, trials, rng, n=N):
    """Return {p: (all_a, mixed_fixed, cycle_or_other, mean_final_rate)}."""
    counts = {p: [0, 0, 0] for p in ps}
    final_rates = {p: [] for p in ps}
    for _ in range(trials):
        adj = random_regular(n, d, rng)
        u = [rng.random() for _ in range(n)]
        prev_all_a = False
        for p in ps:
            state = [1 if x < p else 0 for x in u]
            final, _step, period = run_majority(adj, state)
            rate = sum(final) / n
            final_rates[p].append(rate)
            all_a = period == 1 and rate == 1.0
            # Monotonicity invariant of the nested coupling.
            assert all_a or not prev_all_a, (d, p)
            prev_all_a = all_a
            if all_a:
                counts[p][0] += 1
            elif period == 1:
                counts[p][1] += 1
            else:
                counts[p][2] += 1
    return {p: (counts[p][0], counts[p][1], counts[p][2],
                statistics.mean(final_rates[p])) for p in ps}


def p50(ps, rates):
    """Linear-interpolated p where the all-A rate crosses 0.5, or None."""
    for (p1, r1), (p2, r2) in zip(zip(ps, rates), zip(ps[1:], rates[1:])):
        if r1 < 0.5 <= r2:
            return p1 + (p2 - p1) * (0.5 - r1) / (r2 - r1)
    return None


def main():
    rng = random.Random(SEED)
    for d, ps in P_GRID.items():
        res = sweep(d, ps, TRIALS, rng)
        rates = []
        for p in ps:
            all_a, mixed, other, mean_rate = res[p]
            rates.append(all_a / TRIALS)
            print(f"d={d} p={p:.2f}: all_a={all_a}/{TRIALS} "
                  f"({all_a/TRIALS:.3f}) mixed_fixed={mixed} "
                  f"cycle/other={other} mean_final_A={mean_rate:.3f}")
        print(f"d={d}: interpolated p50 = {p50(ps, rates)}")


if __name__ == "__main__":
    main()
