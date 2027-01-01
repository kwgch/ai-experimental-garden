#!/usr/bin/env python3
"""exp738 follow-up: RMS exponent sweep, flat vs curved boundary,
ellipse (same area), boundary points for special R, kurtosis of E/sqrtR."""
import math
import statistics


def count_disk(R):
    R2 = R * R
    total = 2 * R + 1
    for x in range(1, R + 1):
        total += 2 * (2 * math.isqrt(R2 - x * x) + 1)
    return total


def count_ellipse(R):
    """(x/(2R))^2 + (y/(R/2))^2 <= 1, same area pi R^2. R even."""
    a, b = 2 * R, R // 2
    total = 2 * b + 1
    for x in range(1, a + 1):
        # y^2 <= b^2 (1 - x^2/a^2)
        ymax = math.isqrt((b * b * (a * a - x * x)) // (a * a)) if False else int(b * math.sqrt(max(0.0, 1 - (x / a) ** 2)))
        # fix float rounding by exact integer check: (x/a)^2+(y/b)^2<=1
        while (x * b) ** 2 + ((ymax + 1) * a) ** 2 <= (a * b) ** 2:
            ymax += 1
        while (x * b) ** 2 + (ymax * a) ** 2 > (a * b) ** 2:
            ymax -= 1
        total += 2 * (2 * ymax + 1)
    return total


def boundary_points(R):
    R2 = R * R
    total = 0
    for x in range(-R, R + 1):
        rem = R2 - x * x
        y = math.isqrt(rem)
        if y * y == rem:
            total += 1 if y == 0 else 2
    return total


def errors(center, half, counter=count_disk):
    return [counter(R) - math.pi * R * R for R in range(center - half, center + half + 1)]


def rms(Es):
    return math.sqrt(sum(e * e for e in Es) / len(Es))


def main():
    centers = [30, 100, 300, 1000, 3000, 10000]
    pts = []
    for c in centers:
        half = max(10, min(50, c // 10))
        Es = errors(c, half)
        r = rms(Es)
        pts.append((math.log(c), math.log(r)))
        print(f"center={c} half={half} rms={r:.4f} c={r/math.sqrt(c):.4f} "
              f"mean={statistics.mean(Es):.4f} median={statistics.median(Es):.4f} "
              f"mean_abs={statistics.mean(abs(e) for e in Es):.4f} "
              f"max_abs={max(abs(e) for e in Es):.4f}", flush=True)
    # least squares slope
    mx = statistics.mean(p[0] for p in pts); my = statistics.mean(p[1] for p in pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, y in pts)
    print("loglog_slope", slope, flush=True)
    # flat boundary square [-R,R]^2: count (2R+1)^2, area 4R^2, error 4R+1
    R = 1000
    sq_err = (2 * R + 1) ** 2 - 4 * R * R
    print("square_err_R1000", sq_err, "formula", 4 * R + 1, flush=True)
    Es1000 = errors(1000, 50)
    print("square_err_over_circle_rms", sq_err / rms(Es1000), flush=True)
    # ellipse window (even R only, step 2 to keep b integer; use R=950..1050 step2)
    Eell = [count_ellipse(R) - math.pi * R * R for R in range(950, 1051, 2)]
    print("ellipse_rms", rms(Eell), "mean", statistics.mean(Eell),
          "median", statistics.median(Eell),
          "ratio_to_circle_rms", rms(Eell) / rms(Es1000), flush=True)
    for R in (125, 625, 845):
        print("B", R, boundary_points(R), flush=True)
    # kurtosis of E/sqrtR in window 1000
    zs = [e / math.sqrt(1000) for e in Es1000]
    m = statistics.mean(zs)
    var = statistics.mean((z - m) ** 2 for z in zs)
    kurt = statistics.mean((z - m) ** 4 for z in zs) / var ** 2 - 3
    print("excess_kurtosis_window1000", kurt, "sd_z", math.sqrt(var), flush=True)


if __name__ == "__main__":
    main()
