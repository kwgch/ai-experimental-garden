#!/usr/bin/env python3
"""Independent replication of the projection-sweep cellular automaton experiment."""

import itertools
import math
import random
import zlib

WIDTH = 128
STEPS = 128
RULES = range(256)
OFFSETS = (-2, -1, 0, 1, 2)
TRUE_INPUTS = {-1, 0, 1}
SELECTED_PROJECTIONS = ((0,), (-1, 0), (0, 1), (-1, 1))


def projections():
    """Return all nonempty offset subsets except those containing all true inputs."""
    return tuple(
        projection
        for size in range(1, len(OFFSETS) + 1)
        for projection in itertools.combinations(OFFSETS, size)
        if not TRUE_INPUTS.issubset(projection)
    )


def run_rule(rule, width=WIDTH, steps=STEPS):
    """Generate an elementary cellular automaton using the shared seeded row."""
    rng = random.Random(42)
    row = [rng.randrange(2) for _ in range(width)]
    grid = [row]
    for _ in range(steps - 1):
        previous = grid[-1]
        following = []
        for index in range(width):
            neighborhood = (
                previous[(index - 1) % width] * 4
                + previous[index] * 2
                + previous[(index + 1) % width]
            )
            following.append((rule >> neighborhood) & 1)
        grid.append(following)
    return grid


def packed_grid(grid):
    """Pack row-major cells into bytes, most-significant bit first."""
    packed = bytearray()
    value = 0
    bits = 0
    for row in grid:
        for cell in row:
            value = (value << 1) | cell
            bits += 1
            if bits == 8:
                packed.append(value)
                value = 0
                bits = 0
    if bits:
        packed.append(value << (8 - bits))
    return bytes(packed)


def compression_ratio(grid):
    packed = packed_grid(grid)
    return len(zlib.compress(packed, 9)) / len(packed)


def projection_errors(grid, projection_set=None):
    """Compute each projection's in-sample majority error from 5-cell counts."""
    projection_set = projections() if projection_set is None else projection_set
    neighborhood_counts = [[0, 0] for _ in range(1 << len(OFFSETS))]

    for row, following in zip(grid, grid[1:]):
        width = len(row)
        for index, target in enumerate(following):
            neighborhood = 0
            for offset in OFFSETS:
                neighborhood = (
                    (neighborhood << 1) | row[(index + offset) % width]
                )
            neighborhood_counts[neighborhood][target] += 1

    denominator = (len(grid) - 1) * len(grid[0])
    errors = []
    for projection in projection_set:
        positions = [OFFSETS.index(offset) for offset in projection]
        bucket_counts = [[0, 0] for _ in range(1 << len(projection))]
        for neighborhood, target_counts in enumerate(neighborhood_counts):
            context = 0
            for position in positions:
                context = (context << 1) | ((neighborhood >> (4 - position)) & 1)
            bucket_counts[context][0] += target_counts[0]
            bucket_counts[context][1] += target_counts[1]
        errors.append(
            sum(min(zeros, ones) for zeros, ones in bucket_counts) / denominator
        )
    return errors


def ranks(values):
    """Return one-based average ranks, preserving ties."""
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2
        for position in range(start, end):
            result[ordered[position]] = average_rank
        start = end
    return result


def spearman(left, right):
    """Spearman correlation using average ranks for tied values."""
    left_ranks = ranks(left)
    right_ranks = ranks(right)
    left_mean = math.fsum(left_ranks) / len(left_ranks)
    right_mean = math.fsum(right_ranks) / len(right_ranks)
    covariance = math.fsum(
        (left_rank - left_mean) * (right_rank - right_mean)
        for left_rank, right_rank in zip(left_ranks, right_ranks)
    )
    left_variance = math.fsum((rank - left_mean) ** 2 for rank in left_ranks)
    right_variance = math.fsum((rank - right_mean) ** 2 for rank in right_ranks)
    if left_variance == 0 or right_variance == 0:
        return 0.0
    return covariance / math.sqrt(left_variance * right_variance)


def rank_dispersion_within_rule(errors_by_rule):
    """Std. dev. of each rule's projection ranks, ranked within that rule."""
    dispersions = []
    for errors in errors_by_rule:
        error_ranks = ranks(errors)
        average_rank = math.fsum(error_ranks) / len(error_ranks)
        dispersions.append(
            math.sqrt(
                math.fsum((rank - average_rank) ** 2 for rank in error_ranks)
                / len(error_ranks)
            )
        )
    return dispersions


def rank_dispersion_within_projection(errors_by_rule):
    """Std. dev. of each rule's ranks, ranked across rules per projection."""
    projection_count = len(errors_by_rule[0])
    ranks_by_projection = [
        ranks([errors[index] for errors in errors_by_rule])
        for index in range(projection_count)
    ]
    dispersions = []
    for rule_index in range(len(errors_by_rule)):
        rule_ranks = [
            projection_ranks[rule_index] for projection_ranks in ranks_by_projection
        ]
        average_rank = math.fsum(rule_ranks) / projection_count
        dispersions.append(
            math.sqrt(
                math.fsum((rank - average_rank) ** 2 for rank in rule_ranks)
                / projection_count
            )
        )
    return dispersions


def analyze():
    """Run all 256 rules and calculate the requested summary statistics."""
    projection_set = projections()
    compression = []
    errors_by_rule = []
    for rule in RULES:
        grid = run_rule(rule)
        compression.append(compression_ratio(grid))
        errors_by_rule.append(projection_errors(grid, projection_set))

    mean_errors = [math.fsum(errors) / len(projection_set) for errors in errors_by_rule]
    within_rule_rank_std = rank_dispersion_within_rule(errors_by_rule)
    within_projection_rank_std = rank_dispersion_within_projection(errors_by_rule)

    selected_indices = {
        projection: projection_set.index(projection)
        for projection in SELECTED_PROJECTIONS
    }
    projection_pair_correlations = [
        spearman(
            [errors[index] for errors in errors_by_rule],
            [errors[other] for errors in errors_by_rule],
        )
        for index in range(len(projection_set))
        for other in range(index + 1, len(projection_set))
    ]

    return {
        "projection_count": len(projection_set),
        "mean_error_spearman": spearman(mean_errors, compression),
        "selected": {
            projection: {
                "mean_error": math.fsum(
                    errors[selected_indices[projection]] for errors in errors_by_rule
                )
                / len(RULES),
                "spearman": spearman(
                    [errors[selected_indices[projection]] for errors in errors_by_rule],
                    compression,
                ),
            }
            for projection in SELECTED_PROJECTIONS
        },
        "mean_pairwise_projection_spearman": (
            math.fsum(projection_pair_correlations)
            / len(projection_pair_correlations)
        ),
        "within_rule_rank_std_spearman": spearman(
            within_rule_rank_std, compression
        ),
        "within_projection_rank_std_spearman": spearman(
            within_projection_rank_std, compression
        ),
    }


def format_projection(projection):
    return "{" + ",".join(str(offset) for offset in projection) + "}"


def main():
    results = analyze()
    print(f"Projection count: {results['projection_count']}")
    print(
        "Mean projection error vs. compression ratio Spearman: "
        f"{results['mean_error_spearman']:.12f}"
    )
    for projection, values in results["selected"].items():
        print(
            f"{format_projection(projection)}: mean error "
            f"{values['mean_error']:.12f}; Spearman "
            f"{values['spearman']:.12f}"
        )
    print(
        "Mean pairwise projection Spearman: "
        f"{results['mean_pairwise_projection_spearman']:.12f}"
    )
    print(
        "Spearman of per-rule rank std. within each rule vs. compression "
        f"ratio: {results['within_rule_rank_std_spearman']:.12f}"
    )
    print(
        "Spearman of per-rule ranks within each projection std. vs. compression "
        f"ratio: {results['within_projection_rank_std_spearman']:.12f}"
    )


if __name__ == "__main__":
    main()
