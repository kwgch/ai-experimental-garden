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


def main():
    rng = random.Random(SEED)
    second, maxgap, last = [], [], []
    for _ in range(TRIALS):
        pos = record_positions(rng.random() for _ in range(N))
        last.append(pos[-1] / N)
        second.append(pos[-2] / N if len(pos) >= 2 else 0.0)
        gaps = [b - a for a, b in zip(pos, pos[1:])] + [N - pos[-1]]
        maxgap.append(max(gaps) / N)
    for name, vals in [("last", last), ("second_last", second), ("max_gap", maxgap)]:
        print(f"continuous {name} mean={statistics.mean(vals):.4f} "
              f"se={statistics.pstdev(vals)/math.sqrt(TRIALS):.4f} "
              f"median={statistics.median(vals):.4f}")
    print(f"continuous P(second_last>0.5)={sum(v > 0.5 for v in second)/TRIALS:.4f}")
    print(f"continuous P(max_gap_is_tail) approx via last: mean_last={statistics.mean(last):.4f}")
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
