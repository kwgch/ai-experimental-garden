#!/usr/bin/env python3
"""Independent RBN damage-spreading and attractor-complexity replication."""

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path


N_NODES = 12
NETWORKS_PER_K = 120
DEFAULT_SEED = 130013


@dataclass(frozen=True)
class NetworkMetrics:
    k: int
    network_index: int
    attractor_count: int
    weighted_period: float
    effective_attractors: float
    lambda_value: float


def generate_network(n, k, rng):
    """Return each node's ordered inputs and its Boolean truth-table integer."""
    inputs = []
    truth_tables = []
    for _ in range(n):
        node_inputs = rng.sample(range(n), k)
        inputs.append(node_inputs)
        table = 0
        for entry in range(1 << k):
            table |= rng.getrandbits(1) << entry
        truth_tables.append(table)
    return inputs, truth_tables


def successor_map(n, inputs, truth_tables):
    """Compute the synchronous next state for every one of the 2**n states."""
    state_count = 1 << n
    successors = [0] * state_count
    for state in range(state_count):
        next_state = 0
        for node, node_inputs in enumerate(inputs):
            table_index = 0
            for input_position, source in enumerate(node_inputs):
                table_index |= ((state >> source) & 1) << input_position
            next_state |= ((truth_tables[node] >> table_index) & 1) << node
        successors[state] = next_state
    return successors


def attractor_metrics(successors):
    """Return cycle count, basin-weighted cycle length, and 2**basin entropy."""
    state_count = len(successors)
    attractor_for_state = [-1] * state_count
    cycle_lengths = []
    basin_sizes = []

    for start in range(state_count):
        if attractor_for_state[start] != -1:
            continue

        path = []
        position = {}
        state = start
        while attractor_for_state[state] == -1 and state not in position:
            position[state] = len(path)
            path.append(state)
            state = successors[state]

        if state in position:
            cycle_start = position[state]
            attractor_id = len(cycle_lengths)
            cycle_length = len(path) - cycle_start
            cycle_lengths.append(cycle_length)
            basin_sizes.append(cycle_length)
            for cycle_state in path[cycle_start:]:
                attractor_for_state[cycle_state] = attractor_id
            for tree_state in reversed(path[:cycle_start]):
                attractor_for_state[tree_state] = attractor_id
                basin_sizes[attractor_id] += 1
        else:
            attractor_id = attractor_for_state[state]
            for path_state in reversed(path):
                attractor_for_state[path_state] = attractor_id
                basin_sizes[attractor_id] += 1

    probabilities = [size / state_count for size in basin_sizes]
    entropy = -sum(p * math.log2(p) for p in probabilities if p)
    weighted_period = sum(
        basin_sizes[i] * cycle_lengths[i] for i in range(len(cycle_lengths))
    ) / state_count
    return len(cycle_lengths), weighted_period, 2**entropy


def damage_lambda(successors, n):
    """Average next-state Hamming distance over all states and single-bit flips."""
    state_count = len(successors)
    total_distance = 0
    for state, next_state in enumerate(successors):
        for bit in range(n):
            total_distance += (
                next_state ^ successors[state ^ (1 << bit)]
            ).bit_count()
    return total_distance / (state_count * n)


def analyze_network(n, k, network_index, inputs, truth_tables):
    successors = successor_map(n, inputs, truth_tables)
    count, weighted_period, effective_count = attractor_metrics(successors)
    return NetworkMetrics(
        k=k,
        network_index=network_index,
        attractor_count=count,
        weighted_period=weighted_period,
        effective_attractors=effective_count,
        lambda_value=damage_lambda(successors, n),
    )


def average_ranks(values):
    """Return 1-based ranks, averaging ranks for tied values."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = ((start + 1) + end) / 2
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def spearman(x_values, y_values):
    if len(x_values) != len(y_values) or not x_values:
        raise ValueError("Spearman inputs must have equal, nonzero lengths")
    x_ranks = average_ranks(x_values)
    y_ranks = average_ranks(y_values)
    x_mean = sum(x_ranks) / len(x_ranks)
    y_mean = sum(y_ranks) / len(y_ranks)
    covariance = sum(
        (x - x_mean) * (y - y_mean) for x, y in zip(x_ranks, y_ranks)
    )
    x_variance = sum((x - x_mean) ** 2 for x in x_ranks)
    y_variance = sum((y - y_mean) ** 2 for y in y_ranks)
    if x_variance == 0 or y_variance == 0:
        raise ValueError("Spearman correlation is undefined for constant ranks")
    return covariance / math.sqrt(x_variance * y_variance)


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def run_experiment(seed):
    rng = random.Random(seed)
    metrics = []
    for k in range(1, 5):
        for network_index in range(1, NETWORKS_PER_K + 1):
            inputs, truth_tables = generate_network(N_NODES, k, rng)
            metrics.append(
                analyze_network(
                    N_NODES, k, network_index, inputs, truth_tables
                )
            )
    return metrics


def make_report(seed, metrics):
    all_lambdas = [metric.lambda_value for metric in metrics]
    all_log_counts = [math.log2(metric.attractor_count) for metric in metrics]
    all_periods = [metric.weighted_period for metric in metrics]
    k2 = [metric for metric in metrics if metric.k == 2]
    lines = [
        "# 実験013 独立再現結果",
        "",
        f"- Seed: `{seed}`",
        f"- 対象: {N_NODES}ノード、K=1〜4、各{NETWORKS_PER_K}ネットワーク（計{len(metrics)}件）",
        "- 既存の `experiments/` 配下、ジャーナル、既存結果は参照せず、課題文の仕様だけから実装・計算した。",
        "",
        "## 実装と解釈",
        "",
        "- 各Kを昇順に処理し、全ネットワークで共有する `random.Random(seed)` を1つ使った。各ネットワークではノード番号順に `sample(range(n), K)` で重複なしの順序付き入力を選び、その直後に真理値表の各エントリ（入力パターンの整数昇順）を `getrandbits(1)` で生成した。各呼び出しが消費する乱数はこの入力選択・真理値表生成だけ。",
        "- 入力リスト順を真理値表の入力ビット順とし、ノード番号を状態のビット位置とした。更新は全ノード同時。",
        "- 全状態の後続状態を列挙し、有限関数グラフのサイクルと各流域を分類した。流域確率は流域サイズ/4096、エントロピーは底2。",
        "- λは各状態と各ビット反転について、事前計算した後続状態同士のHamming距離を合計し、4096×12で割った総当たり値。",
        "- 相関は平均順位を使うSpearman相関。周期長は各サイクルの長さをその流域割合で重み付け。",
        "",
        "## 混合母集団（480件）",
        "",
        f"- Spearman(λ, log₂(アトラクタ数)): **{spearman(all_lambdas, all_log_counts):.6f}**",
        f"- Spearman(λ, 流域重み付き平均周期長): **{spearman(all_lambdas, all_periods):.6f}**",
        f"- K=2内 Spearman(λ, log₂(アトラクタ数)): **{spearman([m.lambda_value for m in k2], [math.log2(m.attractor_count) for m in k2]):.6f}**",
        "",
        "## Kごとの中央値",
        "",
        "| K | アトラクタ数 | 流域重み付き平均周期長 | 有効/生アトラクタ数 |",
        "|---:|---:|---:|---:|",
    ]
    for k in range(1, 5):
        group = [metric for metric in metrics if metric.k == k]
        lines.append(
            f"| {k} | {median([m.attractor_count for m in group]):.6f} "
            f"| {median([m.weighted_period for m in group]):.6f} "
            f"| {median([m.effective_attractors / m.attractor_count for m in group]):.6f} |"
        )
    lines.extend(["", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("RESULTS_exp013.md"),
    )
    args = parser.parse_args()
    metrics = run_experiment(args.seed)
    report = make_report(args.seed, metrics)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
