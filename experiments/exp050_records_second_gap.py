"""Exp050: second-last record, max record gap, discrete ties."""
import math
import random
import statistics

N = 1000
TRIALS = 40000
SEED = 20261225


def record_positions(values):
    pos, best = [], -math.inf
    for i, v in enumerate(values, start=1):
        if v > best:
            best = v
            pos.append(i)
    return pos


def record_gaps(pos, n):
    """Internal gaps b-a plus tail n-pos[-1] (definition as recorded)."""
    return [b - a for a, b in zip(pos, pos[1:])] + [n - pos[-1]]


def max_gap_is_tail(pos, n):
    gaps = record_gaps(pos, n)
    return gaps[-1] == max(gaps)


def main():
    rng = random.Random(SEED)
    second, maxgap, last = [], [], []
    tail_is_max = 0
    for _ in range(TRIALS):
        pos = record_positions(rng.random() for _ in range(N))
        last.append(pos[-1] / N)
        second.append(pos[-2] / N if len(pos) >= 2 else 0.0)
        maxgap.append(max(record_gaps(pos, N)) / N)
        tail_is_max += max_gap_is_tail(pos, N)
    for name, vals in [("last", last), ("second_last", second), ("max_gap", maxgap)]:
        print(f"continuous {name} mean={statistics.mean(vals):.4f} "
              f"se={statistics.pstdev(vals)/math.sqrt(TRIALS):.4f} "
              f"median={statistics.median(vals):.4f}")
    print(f"continuous P(second_last>0.5)={sum(v > 0.5 for v in second)/TRIALS:.4f}")
    print(f"continuous P(max_gap_is_tail)={tail_is_max/TRIALS:.4f} mean_last={statistics.mean(last):.4f}")
    for m in (10, 100, 1000, 10000):
        lasts = []
        for _ in range(TRIALS):
            pos = record_positions(rng.randrange(m) for _ in range(N))
            lasts.append(pos[-1] / N)
        print(f"discrete M={m} mean_last={statistics.mean(lasts):.4f} "
              f"se={statistics.pstdev(lasts)/math.sqrt(TRIALS):.4f} "
              f"median={statistics.median(lasts):.4f}")


if __name__ == "__main__":
    main()
