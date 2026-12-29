"""exp495: rotor-router aggregation shape vs external DLA alternative.

Particles start at the origin and follow deterministic rotors (cycle
N->E->S->W, advancing after use) until the first unoccupied site, where
they settle (internal-DLA rule with rotors instead of random walks).
Disk prediction: Rmax ~ sqrt(N/pi), small angular roughness, few holes.
External-DLA alternative: R ~ N^0.585, large roughness.
"""
import json, math, random, statistics

W = 320
OFF = 160
DELTA = (W, 1, -W, -1)  # N, E, S, W in index space (y up)


def aggregate(n, init="allN", seed=495):
    rotor = bytearray(W * W)
    if init == "allE":
        rotor = bytearray([1]) * (W * W)
    elif init == "random":
        rng = random.Random(seed)
        rotor = bytearray(rng.randrange(4) for _ in range(W * W))
    elif init != "allN":
        raise ValueError(init)
    occupied = bytearray(W * W)
    origin = OFF * W + OFF
    coords = []
    paths = []
    delta = DELTA
    for _ in range(n):
        pos = origin
        steps = 0
        while occupied[pos]:
            d = rotor[pos]
            rotor[pos] = (d + 1) & 3
            pos += delta[d]
            steps += 1
        occupied[pos] = 1
        coords.append((pos % W - OFF, pos // W - OFF))
        paths.append(steps)
    return coords, paths


def metrics(n, init="allN", seed=495):
    coords, paths = aggregate(n, init, seed)
    rdisk = math.sqrt(n / math.pi)
    radii = [math.hypot(x, y) for x, y in coords]
    rmax = max(radii)
    sector_max = [0.0] * 72
    for (x, y), r in zip(coords, radii):
        s = int((math.atan2(y, x) + math.pi) / (2 * math.pi) * 72) % 72
        if r > sector_max[s]:
            sector_max[s] = r
    occ = set(coords)
    lim = 0.9 * rdisk
    lim2 = lim * lim
    inside = holes = 0
    b = int(lim) + 1
    for x in range(-b, b + 1):
        for y in range(-b, b + 1):
            if x * x + y * y <= lim2:
                inside += 1
                if (x, y) not in occ:
                    holes += 1
    mean_path = statistics.fmean(paths)
    median_path = statistics.median(paths)
    return {
        "n": n, "init": init, "rdisk": rdisk, "rmax": rmax,
        "rmax_over_rdisk": rmax / rdisk,
        "sector_max_mean": statistics.fmean(sector_max),
        "sector_max_sd": statistics.pstdev(sector_max),
        "sector_max_min": min(sector_max),
        "hole_frac_inside_0p9": holes / inside,
        "mean_path": mean_path, "median_path": median_path,
        "mean_path_over_n_over_pi": mean_path / (n / math.pi),
        "mean_over_median_path": mean_path / median_path if median_path else None,
        "max_path": max(paths),
    }, coords


def main():
    rows = []
    r2000, _ = metrics(2000, "allN")
    print(json.dumps(r2000), flush=True)
    r8000, c_alln = metrics(8000, "allN")
    print(json.dumps(r8000), flush=True)
    rrand, _ = metrics(8000, "random", seed=495001)
    print(json.dumps(rrand), flush=True)
    ralle, c_alle = metrics(8000, "allE")
    print(json.dumps(ralle), flush=True)
    rotated = {(y, -x) for x, y in c_alln}  # clockwise rotation
    print(json.dumps({
        "rmax_ratio_8000_2000": r8000["rmax"] / r2000["rmax"],
        "rand_rmax_diff": rrand["rmax"] - r8000["rmax"],
        "allE_is_exact_rotation_of_allN": set(c_alle) == rotated,
    }), flush=True)


if __name__ == "__main__":
    main()
