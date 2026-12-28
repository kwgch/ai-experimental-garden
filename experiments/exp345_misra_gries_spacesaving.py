"""exp345: Misra-Gries vs SpaceSaving heavy hitters.

Stream: 10 heavies x5000 + 50000 singletons, N=100000.
MG decrement count D should set heavy underestimation; SS keeps heavies
exact but invents phantom counts for singletons (counter sum = N).
Order (singletons first) should swap which method is exact.
Robustness: Zipf alpha=1 stream.
Scale via argv[1] (fraction) for smoke runs.
"""
import random
import statistics
import sys
from collections import Counter

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0


def misra_gries(stream, s):
    counters = {}
    decrements = 0
    for x in stream:
        if x in counters:
            counters[x] += 1
        elif len(counters) < s:
            counters[x] = 1
        else:
            decrements += 1
            dead = []
            for k in counters:
                counters[k] -= 1
                if counters[k] == 0:
                    dead.append(k)
            for k in dead:
                del counters[k]
    return counters, decrements


def space_saving(stream, s):
    counters = {}
    for x in stream:
        if x in counters:
            counters[x] += 1
        elif len(counters) < s:
            counters[x] = 1
        else:
            kmin = min(counters, key=counters.get)
            v = counters.pop(kmin)
            counters[x] = v + 1
    return counters


def heavy_stats(counters, heavies):
    ests = [counters.get(h, 0) for h in heavies]
    return statistics.mean(ests), min(ests), max(ests), sum(1 for e in ests if e > 0)


def main():
    rng = random.Random(345)
    n_heavy_each = max(50, int(5000 * SCALE))
    n_single = max(500, int(50000 * SCALE))
    heavies = list(range(10))
    stream = []
    for h in heavies:
        stream += [h] * n_heavy_each
    stream += list(range(1000, 1000 + n_single))
    shuffled = stream[:]
    rng.shuffle(shuffled)
    print(f"N={len(stream)} heavy_each={n_heavy_each} singletons={n_single}")

    for s in (99, 49, 199, 19):
        c, d = misra_gries(shuffled, s)
        mean, lo, hi, kept = heavy_stats(c, heavies)
        print(f"MG shuffled s={s} D={d} heavy_est_mean={mean:.1f} min={lo} max={hi} kept={kept}/10 sum_counters={sum(c.values())}")

    c = space_saving(shuffled, 99)
    mean, lo, hi, kept = heavy_stats(c, heavies)
    phantom = sorted(v for k, v in c.items() if k not in heavies)
    print(f"SS shuffled s=99 heavy_est_mean={mean:.1f} min={lo} max={hi} kept={kept}/10 "
          f"phantom_n={len(phantom)} phantom_median={statistics.median(phantom):.1f} "
          f"phantom_max={max(phantom)} phantom_min={min(phantom)} sum_counters={sum(c.values())}")

    # singletons first, then heavies (heavies interleaved among themselves)
    single_first = list(range(1000, 1000 + n_single))
    heavy_part = []
    for h in heavies:
        heavy_part += [h] * n_heavy_each
    rng.shuffle(heavy_part)
    sf = single_first + heavy_part
    c, d = misra_gries(sf, 99)
    mean, lo, hi, kept = heavy_stats(c, heavies)
    print(f"MG single_first s=99 D={d} heavy_est_mean={mean:.1f} min={lo} max={hi} kept={kept}/10")
    c = space_saving(sf, 99)
    mean, lo, hi, kept = heavy_stats(c, heavies)
    print(f"SS single_first s=99 heavy_est_mean={mean:.1f} min={lo} max={hi} kept={kept}/10")

    # heavies first (control)
    hf = heavy_part + single_first
    c, d = misra_gries(hf, 99)
    mean, lo, hi, kept = heavy_stats(c, heavies)
    print(f"MG heavy_first s=99 D={d} heavy_est_mean={mean:.1f} kept={kept}/10")

    # threshold items: 1500 vs 500 amid singletons
    t_stream = [0] * max(15, int(1500 * SCALE)) + [1] * max(5, int(500 * SCALE)) \
        + list(range(1000, 1000 + max(980, int(98000 * SCALE))))
    rng.shuffle(t_stream)
    c, d = misra_gries(t_stream, 99)
    print(f"MG threshold N={len(t_stream)} D={d} est1500={c.get(0, 0)} est500={c.get(1, 0)}")

    # robustness: Zipf alpha=1, vocab 10000, N=200000
    vocab = 10000
    weights = [1.0 / i for i in range(1, vocab + 1)]
    n_zipf = max(2000, int(200000 * SCALE))
    zstream = rng.choices(range(vocab), weights=weights, k=n_zipf)
    truth = Counter(zstream)
    c, d = misra_gries(zstream, 99)
    top = max(truth, key=truth.get)
    print(f"MG zipf N={n_zipf} D={d} top_item={top} true={truth[top]} est={c.get(top, 0)} "
          f"ratio={c.get(top, 0) / truth[top]:.4f} kept={len(c)}")
    # error check over all items: est <= true, deficit <= D
    max_deficit = max(truth[i] - c.get(i, 0) for i in truth)
    print(f"MG zipf max_deficit={max_deficit} D={d} bound_ok={max_deficit <= d}")


if __name__ == "__main__":
    main()
