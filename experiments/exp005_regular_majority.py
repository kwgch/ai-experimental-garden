"""実験005: 低次数ノードは本当に錨か — 正則グラフで多数決の全員一致.

実験003 (ERグラフ) では全A固定率が平均次数6で0、8で0.420、10で0.867と
閾値型に立ち上がった。説明候補は「低次数ノードが少数派ポケットの錨になる」。
この説明が正しければ、全員が同次数のランダム正則グラフでは低次数の錨が
存在しないため、平均次数6でも全A固定率が跳ね上がり、次数4でも
ER次数4 (0/300) より大きくなるはず。

条件は実験003と揃える: n=401, 初期A率0.55 (iid), 同期多数決
(近傍+自分、同数は維持), 最大100段, 300試行, seed=20261225.
対照として同seed手順でER次数6も回す (実験003では0/300だった)。

ランダム正則グラフは circulant グラフから二重辺交換 (次数と単純性を保つ)
を繰り返して生成する。
"""
import random
import statistics

N = 401
P_A = 0.55
TRIALS = 300
MAX_STEPS = 100
SEED = 20261225
SWAP_ATTEMPTS = 20000


def random_regular(n, d, rng):
    # circulant: offset 1..d/2 (d は偶数のみ使う)
    assert d % 2 == 0
    edges = []
    adj = [set() for _ in range(n)]
    for k in range(1, d // 2 + 1):
        for i in range(n):
            j = (i + k) % n
            if j not in adj[i]:
                adj[i].add(j)
                adj[j].add(i)
                edges.append((i, j))
    assert all(len(a) == d for a in adj)
    m = len(edges)
    for _ in range(SWAP_ATTEMPTS):
        i1 = rng.randrange(m)
        i2 = rng.randrange(m)
        if i1 == i2:
            continue
        a, b = edges[i1]
        c, e = edges[i2]
        if len({a, b, c, e}) < 4:
            continue
        if rng.random() < 0.5:
            c, e = e, c
        # (a,b),(c,e) -> (a,c),(b,e)
        if c in adj[a] or e in adj[b]:
            continue
        adj[a].discard(b); adj[b].discard(a)
        adj[c].discard(e); adj[e].discard(c)
        adj[a].add(c); adj[c].add(a)
        adj[b].add(e); adj[e].add(b)
        edges[i1] = (a, c)
        edges[i2] = (b, e)
    assert all(len(a) == d for a in adj)
    return [sorted(a) for a in adj]


def er_graph(n, mean_degree, rng):
    p = mean_degree / (n - 1)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adj[i].append(j)
                adj[j].append(i)
    return adj


def run_majority(adj, state):
    seen = {}
    for step in range(MAX_STEPS + 1):
        key = bytes(state)
        if key in seen:
            period = step - seen[key]
            return state, step, period
        seen[key] = step
        new = []
        for i, nbrs in enumerate(adj):
            votes_a = state[i] + sum(state[j] for j in nbrs)
            total = len(nbrs) + 1
            if votes_a * 2 > total:
                new.append(1)
            elif votes_a * 2 < total:
                new.append(0)
            else:
                new.append(state[i])
        if new == state:
            return state, step, 1
        state = new
    return state, MAX_STEPS, 0


def trial_set(label, make_graph, rng):
    counts = {"all_a": 0, "all_b": 0, "mixed_fixed": 0, "cycle": 0, "other": 0}
    final_rates = []
    steps = []
    for _ in range(TRIALS):
        adj = make_graph(rng)
        state = [1 if rng.random() < P_A else 0 for _ in range(N)]
        final, step, period = run_majority(adj, state)
        rate = sum(final) / N
        final_rates.append(rate)
        steps.append(step)
        if period == 1 and rate == 1.0:
            counts["all_a"] += 1
        elif period == 1 and rate == 0.0:
            counts["all_b"] += 1
        elif period == 1:
            counts["mixed_fixed"] += 1
        elif period >= 2:
            counts["cycle"] += 1
        else:
            counts["other"] += 1
    print(f"{label}: " + " ".join(f"{k}={v}/{TRIALS} ({v/TRIALS:.3f})"
                                  for k, v in counts.items()))
    print(f"  mean final A rate={statistics.mean(final_rates):.3f} "
          f"median steps={statistics.median(steps)}")
    return counts


def main():
    rng = random.Random(SEED)
    trial_set("regular d=6", lambda r: random_regular(N, 6, r), rng)
    trial_set("regular d=4", lambda r: random_regular(N, 4, r), rng)
    trial_set("ER mean d=6 (control)", lambda r: er_graph(N, 6, r), rng)


if __name__ == "__main__":
    main()
