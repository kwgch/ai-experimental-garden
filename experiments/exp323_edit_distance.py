"""exp323: Levenshtein distance between random strings. Exact DP."""
import math, random, statistics, sys

def edit_distance(a, b):
    # a,b: sequences of ints; classic DP, O(len(a)*len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[len(b)]

def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)

def rand_str(rng, n, sigma, probs=None):
    if probs is None:
        return [rng.randrange(sigma) for _ in range(n)]
    return rng.choices(range(sigma), weights=probs, k=n)

def run(name, n, m, sigma, reps, seed, probs=None):
    rng = random.Random(seed)
    ds, hs = [], []
    for _ in range(reps):
        a = rand_str(rng, n, sigma, probs)
        b = rand_str(rng, m, sigma, probs)
        ds.append(edit_distance(a, b))
        if n == m:
            hs.append(hamming(a, b))
    mean = statistics.mean(ds); med = statistics.median(ds)
    sd = statistics.pstdev(ds) if reps > 1 else 0.0
    se = sd / math.sqrt(reps)
    print(f"{name} n={n} m={m} sigma={sigma} reps={reps} mean_d={mean:.4f} mean_d/n={mean/n:.5f} "
          f"med_d/n={med/n:.5f} sd_d={sd:.4f} SE_mean_d/n={se/n:.5f} min={min(ds)} max={max(ds)}")
    if hs:
        hm = statistics.mean(hs)
        print(f"{name} hamming_mean/n={hm/n:.5f} edit/hamming={mean/hm:.5f}")
    return mean / n, sd

def main(scale=1.0):
    reps = max(8, int(100 * scale))
    print(f"scale={scale} reps={reps}")
    run("sigma2", 200, 200, 2, reps, 3231)
    run("sigma4", 200, 200, 4, reps, 3232)
    run("sigma20", 200, 200, 20, reps, 3233)
    # finite-n sweep sigma4 (fewer reps for large n)
    run("sigma4_n50", 50, 50, 4, max(8, int(200 * scale)), 3234)
    run("sigma4_n100", 100, 100, 4, max(8, int(200 * scale)), 3235)
    run("sigma4_n400", 400, 400, 4, max(6, int(40 * scale)), 3236)
    # biased binary
    run("biased2_p07", 200, 200, 2, reps, 3237, probs=[0.7, 0.3])
    # unequal lengths robustness
    run("sigma4_unequal", 200, 160, 4, reps, 3238)
    # second seed check for headline sigma4
    run("sigma4_seed2", 200, 200, 4, reps, 9991)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
