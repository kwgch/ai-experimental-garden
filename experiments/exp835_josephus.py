"""exp835: Josephus survivor ratio distribution, k=2.

J(n) = survivor (1-indexed) when every 2nd person is eliminated.
Recurrence J(1)=1, J(n)=((J(n-1)+1) mod n)+1.  Closed form on the
dyadic block n=2^m+r: J=2r+1, ratio f(x)=2x/(1+x), x=r/2^m uniform.
Theory: mean 2(1-ln2)=0.6137, median 2/3, sd 0.2796,
P(ratio<0.5)=1/3, P(ratio>0.9)=0.1818.  Uniform-survivor alternative:
mean=median=0.5, sd=0.2887, P(<0.5)=0.5, odd rate 0.5.
"""
import math
import statistics


def josephus_all(n_max, k=2):
    """J(n) for n=1..n_max via the O(n) recurrence. Returns list, 1-indexed."""
    J = [0] * (n_max + 1)
    J[1] = 1
    for n in range(2, n_max + 1):
        J[n] = (J[n - 1] + k - 1) % n + 1
    return J


def josephus_bruteforce(n, k=2):
    """Independent simulation with a list (small n only)."""
    people = list(range(1, n + 1))
    idx = 0
    while len(people) > 1:
        idx = (idx + k - 1) % len(people)
        people.pop(idx)
    return people[0]


def block_stats(J, lo, hi):
    """Stats of J(n)/n for n in [lo, hi)."""
    ratios = [J[n] / n for n in range(lo, hi)]
    return {
        "count": len(ratios),
        "mean": statistics.fmean(ratios),
        "median": statistics.median(ratios),
        "sd": statistics.pstdev(ratios),
        "p_lt_half": sum(r < 0.5 for r in ratios) / len(ratios),
        "p_gt_09": sum(r > 0.9 for r in ratios) / len(ratios),
        "odd_rate": sum(J[n] % 2 == 1 for n in range(lo, hi)) / len(ratios),
        "max_ratio": max(ratios),
        "min_ratio": min(ratios),
    }


def theory():
    return {
        "mean": 2 * (1 - math.log(2)),
        "median": 2 / 3,
        "p_lt_half": 1 / 3,
        "p_gt_09": 1 - 0.9 / 1.1,
        "alt_uniform_mean": 0.5,
        "alt_uniform_sd": 1 / math.sqrt(12),
    }


if __name__ == "__main__":
    J = josephus_all(2 ** 20 - 1, k=2)
    for label, lo, hi in [("block19", 2 ** 19, 2 ** 20),
                          ("block10", 2 ** 10, 2 ** 11),
                          ("all_1_1e6", 1, 1_000_001)]:
        st = block_stats(J, lo, hi)
        print(label, " ".join(f"{k}={v:.6f}" if isinstance(v, float)
                              else f"{k}={v}" for k, v in st.items()))
    print("theory", theory())
