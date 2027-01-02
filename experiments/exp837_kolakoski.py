"""exp837: Kolakoski sequence density and correlations, N=20M exact.

Kolakoski (Oldenburger-Kolakoski): alphabet {1,2}, run lengths are the
sequence itself: 1,2,2,1,1,2,1,2,2,1,2,2,1,1,2,...
Density of 1s is conjectured 1/2 but unproven.
Self-consistency theory: fraction of runs of length 1 = density of 1s
in the run-length sequence = 1/2, mean run length 1.5,
P(next symbol same) = (1/2)/1.5 = 1/3, lag-1 correlation (-1 encoding)
= 2*(1/3)-1 = -1/3.  iid fair-coin alternative: P(same)=1/2, lag1=0,
block-frequency sd = 0.5/sqrt(block), prefix deviation ~ sqrt(N).
"""
import math
import statistics
from array import array


def generate(n, init=(1, 2, 2), r0=2, sym0=1, checkpoints=()):
    """Generate n terms. Returns (seq bytearray, run_lengths array('b'),
    max_prefix_deviation, {checkpoint: max_dev_up_to_checkpoint}).

    Deviation |#1 - m/2| is monotone within a run, so its max over
    prefixes is attained at a run boundary (up to the final partial run).
    """
    seq = bytearray(init)
    lengths = array("b")
    # runs already present in init: reconstruct their lengths/symbols
    run_sym = init[0]
    run_len = 0
    for v in init:
        if v == run_sym:
            run_len += 1
        else:
            lengths.append(run_len)
            run_sym, run_len = v, 1
    lengths.append(run_len)
    count1 = seq.count(1)
    max_dev = abs(count1 - len(seq) / 2)
    cps = sorted(checkpoints)
    cp_max = {}
    r, sym = r0, sym0
    append = seq.append
    while len(seq) < n:
        L = seq[r]
        r += 1
        lengths.append(L)
        if sym == 1:
            count1 += L
        append(sym)
        if L == 2:
            append(sym)
        sym = 3 - sym
        m = len(seq)
        dev = abs(count1 - m / 2)
        if dev > max_dev:
            max_dev = dev
        while cps and m >= cps[0]:
            cp_max[cps.pop(0)] = max_dev
    del seq[n:]
    while cps:
        cp_max[cps.pop(0)] = max_dev
    return seq, lengths, max_dev, cp_max


def stats(seq, lengths, max_dev):
    n = len(seq)
    freq1 = seq.count(1) / n
    blocks = [seq[i:i + 1_000_000].count(1) / 1_000_000
              for i in range(0, n - 999_999, 1_000_000)]
    block_sd = statistics.pstdev(blocks)
    iid_sd = 0.5 / math.sqrt(1_000_000)
    len1_frac = lengths.count(1) / len(lengths)
    # same-symbol transitions: one per length-2 run (boundary effects <2)
    p_same = lengths.count(2) / (n - 1)
    mu = 2 * freq1 - 1
    exy = 2 * p_same - 1
    lag1 = (exy - mu * mu) / (1 - mu * mu)
    return {
        "n": n,
        "freq1": freq1,
        "deviation": seq.count(1) - n / 2,
        "block_mean": statistics.fmean(blocks),
        "block_median": statistics.median(blocks),
        "block_sd": block_sd,
        "block_sd_ratio_iid": block_sd / iid_sd,
        "block_min": min(blocks),
        "block_max": max(blocks),
        "len1_run_frac": len1_frac,
        "mean_run_len": n / len(lengths),
        "p_same": p_same,
        "lag1": lag1,
        "max_prefix_dev": max_dev,
        "max_prefix_dev_over_sqrt_n": max_dev / math.sqrt(n),
        "count_111": seq.count(b"\x01\x01\x01"),
        "count_222": seq.count(b"\x02\x02\x02"),
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    seq, lengths, max_dev, _ = generate(20_000_000)
    st = stats(seq, lengths, max_dev)
    print("exp837 main N=20M")
    for k, v in st.items():
        print(f"  {k} = {v}")
    # robustness: other seed (2,2,1,1,2,...)
    seq2, lengths2, max_dev2, _ = generate(20_000_000, init=(2, 2, 1, 1),
                                           r0=2, sym0=2)
    st2 = stats(seq2, lengths2, max_dev2)
    print("exp837 variant seed 2-start")
    for k in ("freq1", "block_sd_ratio_iid", "lag1", "len1_run_frac",
              "max_prefix_dev_over_sqrt_n"):
        print(f"  {k} = {st2[k]}")
    print(f"  freq1_diff = {abs(st['freq1'] - st2['freq1'])}")
    print(f"elapsed {time.time() - t0:.1f}s")
