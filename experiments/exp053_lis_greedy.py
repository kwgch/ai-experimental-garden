"""Exp053: LIS of random permutation vs greedy increasing subsequence."""
import bisect, random, statistics

def lis_len(seq):
    tails = []
    for x in seq:
        i = bisect.bisect_left(tails, x)  # strict increase
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)

def greedy_len(seq):
    last = None; k = 0
    for x in seq:
        if last is None or x > last:
            last = x; k += 1
    return k

def run(n, trials, seed):
    rng = random.Random(seed)
    lis, lds, greedy = [], [], []
    base = list(range(n))
    for _ in range(trials):
        rng.shuffle(base)
        lis.append(lis_len(base))
        lds.append(lis_len([-x for x in base]))
        greedy.append(greedy_len(base))
    return lis, lds, greedy

def discrete(n, m, trials, seed):
    rng = random.Random(seed)
    return [lis_len([rng.randrange(m) for _ in range(n)]) for _ in range(trials)]

def summ(name, xs):
    print(f"{name} mean={statistics.mean(xs):.4f} sd={statistics.pstdev(xs):.4f} "
          f"se={statistics.pstdev(xs)/len(xs)**0.5:.4f} min={min(xs)} max={max(xs)} trials={len(xs)}")

if __name__ == "__main__":
    lis1, _, _ = run(1000, 4000, 53001)
    summ("n1000 LIS", lis1)
    lis10, lds10, greedy10 = run(10000, 1000, 53002)
    summ("n10000 LIS", lis10)
    summ("n10000 LDS", lds10)
    summ("n10000 greedy", greedy10)
    print(f"ratio LIS 10000/1000 = {statistics.mean(lis10)/statistics.mean(lis1):.4f}")
    print(f"LIS-LDS mean diff = {statistics.mean(lis10)-statistics.mean(lds10):.4f}")
    lis10b, _, greedy10b = run(10000, 500, 53999)
    summ("n10000 LIS seed2", lis10b)
    summ("n10000 greedy seed2", greedy10b)
    summ("discrete M100 n10000 LIS", discrete(10000, 100, 500, 53003))
