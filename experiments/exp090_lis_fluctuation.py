"""Exp090: LIS length of random permutation; mean/sd/skew scaling."""
import bisect, math, random, statistics

def lis_len(seq):
    tails = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)

def trial(n, trials, seed):
    rng = random.Random(seed)
    base = list(range(n))
    out = []
    for _ in range(trials):
        rng.shuffle(base)
        out.append(lis_len(base))
    return out

def summarize(xs):
    m = statistics.fmean(xs)
    sd = statistics.pstdev(xs)
    skew = statistics.fmean([(x - m) ** 3 for x in xs]) / sd ** 3
    return m, sd, skew

def main():
    for n, trials, seed in [(10000, 2000, 9001), (10000, 2000, 9002),
                            (1000, 8000, 9003)]:
        xs = trial(n, trials, seed)
        m, sd, sk = summarize(xs)
        se = sd / math.sqrt(trials)
        print(f"n={n} trials={trials} seed={seed} mean={m:.4f} se={se:.4f} "
              f"sd={sd:.4f} skew={sk:.4f} min={min(xs)} max={max(xs)} "
              f"p_gt_2sqrt={sum(x > 2*math.sqrt(n) for x in xs)/trials:.4f}")

if __name__ == "__main__":
    main()
