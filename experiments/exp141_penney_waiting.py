"""exp141: Penney pattern waiting times -- same occurrence probability,
different waiting means?

All length-3 patterns occur with prob 1/8 per position, but mean waiting
times differ by self-overlap (autocorrelation): HHH 14, HTH 10, HHT 8.
Alternative mechanism: positions independent -> geometric mean 8 for all.
Positions counted = coin flips until first completion; summaries separate
mean / median / sd (heavy right tail: mean >> median for HHH).
Robustness: biased coin p(H)=0.6 (ordering reversal HTT vs HHH) and
length-4 patterns HHHH (30) vs HTHT (20).
Race: THH before HHH with prob 7/8 despite equal occurrence rates.
"""
import random
import statistics
import sys
import time


def transitions(pat):
    """trans[state][bit] -> new matched-prefix length (bit 1=H, 0=T)."""
    m = len(pat)
    trans = []
    for s in range(m):
        row = []
        for bit in (0, 1):
            t = pat[:s] + ("H" if bit else "T")
            k = min(m, s + 1)
            while k > 0 and not t.endswith(pat[:k]):
                k -= 1
            row.append(k)
        trans.append(row)
    return trans


def wait_times(pat, reps, seed, p=0.5):
    rng = random.Random(seed)
    trans = transitions(pat)
    m = len(pat)
    out = []
    for _ in range(reps):
        s = 0
        t = 0
        while True:
            bit = 1 if rng.random() < p else 0
            t += 1
            s = trans[s][bit]
            if s == m:
                break
        out.append(t)
    return out


def race(a, b, reps, seed):
    """Fraction of trials where pattern a completes before b (same length)."""
    rng = random.Random(seed)
    m = len(a)
    wins = 0
    for _ in range(reps):
        hist = ""
        while True:
            hist += "H" if rng.random() < 0.5 else "T"
            if hist.endswith(a):
                wins += 1
                break
            if hist.endswith(b):
                break
            hist = hist[-(m - 1):]
    return wins / reps


def report(pat, reps, seed, p=0.5, label=""):
    w = wait_times(pat, reps, seed, p)
    mean = statistics.fmean(w)
    se = statistics.stdev(w) / reps ** 0.5
    w_sorted = sorted(w)
    med = statistics.median(w)
    q90 = w_sorted[int(0.9 * reps)]
    print(f"{label} pat={pat} p={p} reps={reps} mean={mean:.3f} SE={se:.3f} "
          f"median={med} sd={statistics.stdev(w):.3f} q90={q90}", flush=True)
    return mean


def main():
    t0 = time.time()
    if "--smoke" in sys.argv:
        report("HHH", 2000, 1, label="smoke")
        print(f"race THH before HHH smoke={race('THH', 'HHH', 2000, 2):.3f}")
        print(f"elapsed={time.time()-t0:.2f}s")
        return
    report("HHH", 80000, 141000)
    report("HHH", 40000, 999141, label="altseed")
    report("HHT", 80000, 141100)
    report("HTH", 80000, 141200)
    report("HTT", 40000, 141300)
    r = race("THH", "HHH", 80000, 141400)
    print(f"race THH before HHH={r:.4f} SE={(r*(1-r)/80000)**0.5:.4f}",
          flush=True)
    report("HHH", 60000, 141500, p=0.6, label="biased")
    report("HTT", 60000, 141600, p=0.6, label="biased")
    report("HTH", 60000, 141700, p=0.6, label="biased")
    report("HHHH", 60000, 141800, label="len4")
    report("HTHT", 60000, 141900, label="len4")
    print(f"elapsed={time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
