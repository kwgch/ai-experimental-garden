#!/usr/bin/env python3
"""Reproduce experiment 042: direct Pólya urn simulations."""

import numpy as np


N_TRIALS = 20_000
N_DRAWS = 1_000
N_BOOTSTRAP = 1_000
BOOTSTRAP_BATCH = 32

# Independent, fixed seeds make each condition and its bootstrap reproducible.
CONDITIONS = (
    ("a=b=c=1", 1, 1, 1, 420_421, 421_421),
    ("a=b=5, c=1", 5, 5, 1, 420_422, 421_422),
    ("a=b=1, c=5", 1, 1, 5, 420_423, 421_423),
    ("a=b=1, c=0", 1, 1, 0, 420_424, 421_424),
    ("a=b=c=1 (independent repeat)", 1, 1, 1, 420_425, 421_425),
)


def simulate(a, b, c, seed):
    """Simulate trials in draw-major order; within each draw, trials are ordered."""
    rng = np.random.Generator(np.random.PCG64(seed))
    red_count = np.zeros(N_TRIALS, dtype=np.int32)
    first_five_red = np.ones(N_TRIALS, dtype=bool)
    last_five_red = np.ones(N_TRIALS, dtype=bool)

    for draw in range(N_DRAWS):
        red_probability = (a + c * red_count) / (a + b + c * draw)
        red_draw = rng.random(N_TRIALS) < red_probability
        red_count += red_draw
        if draw < 5:
            first_five_red &= red_draw
        if draw >= N_DRAWS - 5:
            last_five_red &= red_draw

    fractions = red_count / N_DRAWS
    indicators = {
        "0.4 <= fraction <= 0.6": (fractions >= 0.4) & (fractions <= 0.6),
        "fraction > 0.9 or < 0.1": (fractions > 0.9) | (fractions < 0.1),
        "first 5 draws all red": first_five_red,
        "last 5 draws all red": last_five_red,
    }
    return fractions, indicators


def summarize(fractions, bootstrap_seed):
    """Return descriptive statistics and bootstrap SEs for location/quantiles."""
    observed = np.array(
        [
            np.mean(fractions),
            np.std(fractions, ddof=1),
            np.median(fractions),
            np.quantile(fractions, 0.10, method="linear"),
            np.quantile(fractions, 0.90, method="linear"),
        ]
    )
    bootstrap_rng = np.random.Generator(np.random.PCG64(bootstrap_seed))
    bootstrap_statistics = np.empty((N_BOOTSTRAP, 5), dtype=np.float64)
    for start in range(0, N_BOOTSTRAP, BOOTSTRAP_BATCH):
        stop = min(start + BOOTSTRAP_BATCH, N_BOOTSTRAP)
        indices = bootstrap_rng.integers(
            0, fractions.size, size=(stop - start, fractions.size)
        )
        samples = fractions[indices]
        bootstrap_statistics[start:stop] = np.column_stack(
            (
                np.mean(samples, axis=1),
                np.std(samples, axis=1, ddof=1),
                np.median(samples, axis=1),
                np.quantile(samples, 0.10, axis=1, method="linear"),
                np.quantile(samples, 0.90, axis=1, method="linear"),
            )
        )
    bootstrap_se = np.std(bootstrap_statistics, axis=0, ddof=1)
    return observed, bootstrap_se


def probability_and_se(indicator):
    probability = np.mean(indicator)
    standard_error = np.sqrt(probability * (1.0 - probability) / indicator.size)
    return probability, standard_error


def main():
    print("Experiment 042 — Pólya urn, direct simulation")
    print(
        f"Simulation: {N_TRIALS:,} independent trials per condition, "
        f"{N_DRAWS:,} draws per trial; each draw returns the ball and adds c "
        "balls of its colour."
    )
    print(
        "RNG: NumPy Generator(PCG64). For each condition, one RNG generates "
        "uniforms draw by draw, with trials in ascending index order within "
        "each draw; condition streams use the listed independent seeds."
    )
    print(
        f"Quantiles use NumPy's linear interpolation convention. Descriptive "
        f"statistic SEs: nonparametric bootstrap ({N_BOOTSTRAP:,} resamples, "
        "resampling trials with replacement; ddof=1 across bootstrap "
        "statistics), with an independent PCG64 stream and listed seed; "
        f"bootstrap index arrays are generated in batches of {BOOTSTRAP_BATCH}, "
        "resample rows in order and trial-index slots in row-major order. "
        "Probability SEs use sqrt(p_hat*(1-p_hat)/n)."
    )
    print(
        "Thresholds are evaluated exactly as stated: central interval includes "
        "both endpoints; tail event is strictly >0.9 or strictly <0.1."
    )

    for label, a, b, c, simulation_seed, bootstrap_seed in CONDITIONS:
        fractions, indicators = simulate(a, b, c, simulation_seed)
        estimates, ses = summarize(fractions, bootstrap_seed)
        print(f"\nCondition: {label}")
        print(
            f"  simulation seed={simulation_seed}; bootstrap seed={bootstrap_seed}; "
            f"trials={N_TRIALS:,}"
        )
        for name, estimate, se in zip(
            ("mean", "sd (ddof=1)", "median", "10th percentile", "90th percentile"),
            estimates,
            ses,
        ):
            print(f"  {name}: {estimate:.6f} (SE {se:.6f})")
        for name, indicator in indicators.items():
            probability, se = probability_and_se(indicator)
            print(
                f"  P({name}): {probability:.6f} "
                f"(SE {se:.6f}; {int(indicator.sum()):,}/{N_TRIALS:,})"
            )

    # For c=1, after k consecutive red draws the urn has 1+k red and 1 white.
    # Thus P(first 5 red) = product_{k=0}^4 (1+k)/(2+k) = 1/6.
    exact = np.prod([(1 + k) / (2 + k) for k in range(5)])
    print(
        "\nExact main-condition probability, derived from the successive "
        "conditional red-draw probabilities:"
    )
    print("  P(first 5 draws all red) = (1/2)(2/3)(3/4)(4/5)(5/6) = 1/6")
    print(f"  decimal: {exact:.12f} (exact value; no sampling SE)")


if __name__ == "__main__":
    main()
