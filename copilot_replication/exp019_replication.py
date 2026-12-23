#!/usr/bin/env python3
"""Independent Braess-paradox frequency replication using only the stdlib."""

import argparse
import itertools
import json
import math
import random


EDGE_NAMES = ("sa", "at", "sb", "bt", "cross")
ROUTES = (
    (1, 1, 0, 0, 0),
    (0, 0, 1, 1, 0),
    (1, 0, 0, 1, 1),
)
LOG_LOW = math.log(0.1)
LOG_HIGH = math.log(10.0)
KKT_TOLERANCE = 1e-10
HARM_TOLERANCE = 1e-10


def _solve_linear_system(matrix, rhs):
    """Solve a small dense system by Gaussian elimination with pivoting."""
    augmented = [list(row) + [value] for row, value in zip(matrix, rhs)]
    size = len(rhs)
    for column in range(size):
        pivot = max(range(column, size),
                    key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ArithmeticError("singular active-set system")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(augmented[row], augmented[column])
                ]
    return [augmented[row][-1] for row in range(size)]


def _route_coefficients(slopes, intercepts, route_ids):
    active_routes = [ROUTES[index] for index in route_ids]
    linear = [
        sum(route[edge] * intercepts[edge] for edge in range(len(EDGE_NAMES)))
        for route in active_routes
    ]
    hessian = [
        [
            sum(
                active_routes[row][edge] * slopes[edge] * active_routes[column][edge]
                for edge in range(len(EDGE_NAMES))
            )
            for column in range(len(active_routes))
        ]
        for row in range(len(active_routes))
    ]
    return hessian, linear


def solve_equilibrium(slopes, intercepts, route_ids):
    """Minimize Beckmann's potential by active-set enumeration and KKT checks."""
    if len(slopes) != len(EDGE_NAMES) or len(intercepts) != len(EDGE_NAMES):
        raise ValueError("expected five edge slopes and five intercepts")
    if not route_ids or any(index not in range(len(ROUTES)) for index in route_ids):
        raise ValueError("invalid route set")
    if len(set(route_ids)) != len(route_ids):
        raise ValueError("route IDs must be unique")
    if any(slope <= 0 for slope in slopes):
        raise ValueError("edge slopes must be positive")

    route_count = len(route_ids)
    for active_size in range(1, route_count + 1):
        for active_positions in itertools.combinations(range(route_count), active_size):
            active_ids = [route_ids[position] for position in active_positions]
            hessian, linear = _route_coefficients(slopes, intercepts, active_ids)
            kkt_matrix = [
                row + [-1.0] for row in hessian
            ] + [[1.0] * active_size + [0.0]]
            solution = _solve_linear_system(
                kkt_matrix, [-value for value in linear] + [1.0]
            )
            active_flows = solution[:-1]
            multiplier = solution[-1]
            if min(active_flows) < -KKT_TOLERANCE:
                continue

            flows = [0.0] * route_count
            for position, flow in zip(active_positions, active_flows):
                flows[position] = 0.0 if abs(flow) < 1e-13 else flow
            flow_total = sum(flows)
            if flow_total <= 0:
                continue
            flows = [flow / flow_total for flow in flows]

            edge_flows = [
                sum(ROUTES[route_ids[position]][edge] * flows[position]
                    for position in range(route_count))
                for edge in range(len(EDGE_NAMES))
            ]
            route_costs = [
                sum(
                    ROUTES[route_ids[position]][edge]
                    * (slopes[edge] * edge_flows[edge] + intercepts[edge])
                    for edge in range(len(EDGE_NAMES))
                )
                for position in range(route_count)
            ]
            used_costs = [
                route_costs[position] for position, flow in enumerate(flows)
                if flow > KKT_TOLERANCE
            ]
            if not used_costs:
                continue
            common_cost = sum(used_costs) / len(used_costs)
            if any(cost < common_cost - KKT_TOLERANCE for cost in route_costs):
                continue
            if any(abs(cost - common_cost) > KKT_TOLERANCE for cost in used_costs):
                continue
            return {
                "flows": flows,
                "edge_flows": edge_flows,
                "route_costs": route_costs,
                "user_cost": sum(
                    flow * cost for flow, cost in zip(flows, route_costs)
                ),
            }
    raise ArithmeticError("no KKT-feasible active set found")


def coefficients_for_seed(seed, samples):
    """Generate edge slope/intercept pairs in the documented fixed order."""
    rng = random.Random(seed)
    for _ in range(samples):
        slopes = []
        intercepts = []
        for _edge in EDGE_NAMES:
            slopes.append(math.exp(rng.uniform(LOG_LOW, LOG_HIGH)))
            intercepts.append(math.exp(rng.uniform(LOG_LOW, LOG_HIGH)))
        yield slopes, intercepts


def _average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = ((start + 1) + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return ranks


def spearman(left, right):
    """Spearman's rho, using average ranks for ties."""
    if len(left) != len(right) or not left:
        raise ValueError("Spearman inputs must have equal, nonzero lengths")
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    covariance = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_ranks, right_ranks)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left_ranks)
    right_variance = sum((value - right_mean) ** 2 for value in right_ranks)
    if left_variance == 0 or right_variance == 0:
        return 0.0
    return covariance / math.sqrt(left_variance * right_variance)


def _quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def run_experiment(samples=12000, seeds=(19019, 19020)):
    observations = []
    for seed in seeds:
        for slopes, intercepts in coefficients_for_seed(seed, samples):
            before = solve_equilibrium(slopes, intercepts, (0, 1))["user_cost"]
            after_result = solve_equilibrium(slopes, intercepts, (0, 1, 2))
            after = after_result["user_cost"]
            relative_change = (after - before) / before
            slope_ratio = (
                slopes[0] + slopes[4] + slopes[3]
            ) / (slopes[1] + slopes[2])
            observations.append({
                "seed": seed,
                "before": before,
                "after": after,
                "difference": after - before,
                "relative_change": relative_change,
                "slope_ratio": slope_ratio,
                "cross_intercept": intercepts[4],
            })

    harmful = [item["relative_change"] for item in observations
               if item["difference"] > HARM_TOLERANCE]
    improvements = sum(
        item["difference"] < -HARM_TOLERANCE for item in observations
    )
    neutral = len(observations) - len(harmful) - improvements
    changes = [item["relative_change"] for item in observations]
    report = {
        "samples_per_seed": samples,
        "seeds": list(seeds),
        "total_samples": len(observations),
        "harm_absolute_cost_tolerance": HARM_TOLERANCE,
        "harm_count": len(harmful),
        "harm_rate": len(harmful) / len(observations),
        "improvement_count": improvements,
        "improvement_rate": improvements / len(observations),
        "neutral_count": neutral,
        "neutral_rate": neutral / len(observations),
        "harm_relative_increase": {
            "median": _quantile(harmful, 0.5) if harmful else None,
            "p95_linear_interpolation": _quantile(harmful, 0.95) if harmful else None,
            "maximum": max(harmful) if harmful else None,
        },
        "spearman_slope_ratio_vs_relative_change": spearman(
            [item["slope_ratio"] for item in observations], changes
        ),
        "spearman_cross_fixed_cost_vs_relative_change": spearman(
            [item["cross_intercept"] for item in observations], changes
        ),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19019, 19020])
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    print(json.dumps(run_experiment(args.samples, tuple(args.seeds)),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
