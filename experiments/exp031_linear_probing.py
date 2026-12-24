#!/usr/bin/env python3
"""Experiment 031: primary clustering in linear-probing hashing.

Knuth: unsuccessful probes ~ 0.5*(1+1/(1-a)^2), successful ~
0.5*(1+1/(1-a)). Alternative mechanism (independent probes, as in
double hashing): unsuccessful ~ 1/(1-a). At a=0.9 the two differ
5x (50.5 vs 10). Also median unsuccessful probes (mean is tail
driven) and max cluster length (Borel-type tail, decay rate
a-1-ln a).
"""
import math
import random
import statistics


def knuth_unsuccessful(a):
    return 0.5 * (1.0 + 1.0 / (1.0 - a) ** 2)


def knuth_successful(a):
    return 0.5 * (1.0 + 1.0 / (1.0 - a))


def max_cluster(table):
    n = len(table)
    if all(table):
        return n
    best = cur = 0
    for i in range(2 * n):
        if table[i % n]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
            if i >= n:
                break
    return best


def build(n, m, rng, mode):
    """Insert m keys; return (table, insertion probe counts)."""
    table = [False] * n
    probes = []
    for _ in range(m):
        home = rng.randrange(n)
        step = 1 if mode == "linear" else rng.randrange(1, n)
        pos, cnt = home, 1
        while table[pos]:
            pos = (pos + step) % n
            cnt += 1
        table[pos] = True
        probes.append(cnt)
    return table, probes


def unsuccessful_samples(table, rng, samples, mode):
    n = len(table)
    out = []
    for _ in range(samples):
        pos = rng.randrange(n)
        step = 1 if mode == "linear" else rng.randrange(1, n)
        cnt = 1
        while table[pos]:
            pos = (pos + step) % n
            cnt += 1
        out.append(cnt)
    return out


def run(n=10007, tables=80, seed=42, unsucc_samples=2000):
    rng = random.Random(seed)
    res = {}
    for a in (0.5, 0.9):
        m = int(a * n)
        for mode in ("linear", "double"):
            if a == 0.5 and mode == "double":
                continue
            succ_means, unsucc_means, max_clusters = [], [], []
            pooled_unsucc = []
            for _ in range(tables):
                table, probes = build(n, m, rng, mode)
                succ_means.append(sum(probes) / len(probes))
                u = unsuccessful_samples(table, rng, unsucc_samples, mode)
                unsucc_means.append(sum(u) / len(u))
                pooled_unsucc.extend(u)
                if mode == "linear":
                    max_clusters.append(max_cluster(table))
            key = f"a{a}_{mode}"
            res[key + "_succ"] = statistics.mean(succ_means)
            res[key + "_unsucc"] = statistics.mean(unsucc_means)
            res[key + "_unsucc_se"] = (
                statistics.pstdev(unsucc_means) / math.sqrt(tables))
            res[key + "_unsucc_median"] = statistics.median(pooled_unsucc)
            if max_clusters:
                res[key + "_max_cluster"] = statistics.mean(max_clusters)
                res[key + "_max_cluster_median"] = statistics.median(
                    max_clusters)
    res["ratio_unsucc_a0.9"] = (res["a0.9_linear_unsucc"]
                                / res["a0.9_double_unsucc"])
    return res


def main():
    for seed, tables in ((42, 80), (1234, 40)):
        r = run(tables=tables, seed=seed)
        print(f"seed={seed} tables={tables}")
        for k, v in r.items():
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
