#!/usr/bin/env python3
"""exp737 transfer D x A: Gauss circle problem.

N(R) = #{(x,y) in Z^2 : x^2+y^2 <= R^2}, E(R) = N(R) - pi R^2.
Exact counting via floor-sum. Alternative mechanism: Poisson points
(count sd sqrt(pi) R). Robustness: centre shifted to (1/2,1/2).
Definition (A): boundary points B(R) = #{x^2+y^2 = R^2} is exactly the
difference between <= and < conventions.
"""
import math
import statistics


def count_disk(R):
    # Count by columns: x from -R..R, y_max = floor(sqrt(R^2-x^2)), count 2*y_max+1.
    # Symmetry x -> -x halves the work. Verified vs brute force in tests.
    R2 = R * R
    total = 2 * R + 1  # x = 0 column
    for x in range(1, R + 1):
        total += 2 * (2 * math.isqrt(R2 - x * x) + 1)
    return total


def count_disk_shifted(R):
    """Centre (0.5, 0.5): count integer (x,y) with (x-.5)^2+(y-.5)^2 <= R^2.
    Substitute u = 2x-1 (odd), v = 2y-1 (odd): u^2+v^2 <= 4R^2."""
    lim = 4 * R * R
    total = 0
    u = 1
    while u * u < lim:
        vmax2 = lim - u * u
        # odd v with v^2 <= vmax2: v in {-(2k-1)..} count = 2*floor((sqrt(vmax2)+1)/2)
        vm = math.isqrt(vmax2)
        cnt_v = 2 * ((vm + 1) // 2)
        total += 2 * cnt_v  # u and -u
        u += 2
    return total


def boundary_points(R):
    """B(R) = #{(x,y): x^2+y^2 = R^2} exact."""
    R2 = R * R
    total = 0
    for x in range(-R, R + 1):
        rem = R2 - x * x
        y = math.isqrt(rem)
        if y * y == rem:
            total += 1 if y == 0 else 2
    return total


def window_stats(center, half=50, counter=count_disk):
    Es = []
    for R in range(center - half, center + half + 1):
        Es.append(counter(R) - math.pi * R * R)
    rms = math.sqrt(sum(e * e for e in Es) / len(Es))
    return {
        "center": center, "n": len(Es),
        "mean": statistics.mean(Es), "median": statistics.median(Es),
        "rms": rms, "mean_abs": statistics.mean(abs(e) for e in Es),
        "median_abs": statistics.median(abs(e) for e in Es),
        "max_abs": max(abs(e) for e in Es),
        "frac_pos": sum(1 for e in Es if e > 0) / len(Es),
        "c_rms_sqrtR": rms / math.sqrt(center),
    }


def main():
    for center in (100, 1000):
        st = window_stats(center)
        print("window", st, flush=True)
    st1000 = window_stats(1000)
    st100 = window_stats(100)
    print("rms_ratio_1000_100", st1000["rms"] / st100["rms"], flush=True)
    print("mean_abs_over_rms", st1000["mean_abs"] / st1000["rms"], flush=True)
    print("poisson_sd_R1000", math.sqrt(math.pi) * 1000,
          "ratio_to_rms", math.sqrt(math.pi) * 1000 / st1000["rms"], flush=True)
    print("E1000", count_disk(1000) - math.pi * 1000 ** 2, "N1000", count_disk(1000), flush=True)
    for R in (65, 1000):
        print("B", R, boundary_points(R), flush=True)
    Bs = [boundary_points(R) for R in range(950, 1051)]
    print("B_window950_1050 median", statistics.median(Bs),
          "mean", statistics.mean(Bs), "max", max(Bs), flush=True)
    sts = window_stats(1000, counter=count_disk_shifted)
    print("shifted_window1000", sts, "rms_ratio", sts["rms"] / st1000["rms"], flush=True)


if __name__ == "__main__":
    main()
