"""exp421: ビットマップ圧縮は密度とクラスタでどう交差するか。

U=2^22 の集合について bits/elem を比較: raw / Roaring(array対bitmap
container、閾値4096) / Roaring+run / varint delta / Elias gamma delta /
WAH(31bit group、fill coalescing)。
代替機構: Roaringが常時最良、WAHは疎で圧縮が効く。
予測: 疎ではRoaringは16bit/elem固定でvarint/gammaに負け、WAHは孤立要素
64bitで最悪。クラスタではrun containerだけが桁で縮む。
"""
import os
import random
import statistics
from collections import Counter

SCALE = float(os.environ.get("SCALE", "1"))
U = 1 << 22
CH = 65536
G = 31


def sizes(elems):
    """elems: sorted list. Returns bits/elem per representation + diagnostics."""
    n = len(elems)
    cnt = Counter()
    runstart = Counter()
    gcnt = Counter()
    var_bits = 0
    gam_bits = 0
    prev = -2
    for e in elems:
        cnt[e // CH] += 1
        gcnt[e // G] += 1
        if e > prev + 1:
            runstart[e // CH] += 1
        gap = e - prev if prev >= 0 else e + 1
        x = gap - 1
        b = 1
        while x >= 128:
            x >>= 7
            b += 1
        var_bits += 8 * b
        gam_bits += 2 * (gap.bit_length() - 1) + 1
        prev = e
    roar = sum(min(16 * c, CH) for c in cnt.values())
    roarrun = sum(min(16 * c, CH, 32 * runstart.get(k, 0))
                  for k, c in cnt.items())
    bitmap_frac = (sum(1 for c in cnt.values() if c > 4096)
                   / max(1, len(cnt)))
    # WAH words: scan groups in order; empty stretches = 1 fill word,
    # consecutive full groups merge into 1 fill word, literal = 1 word each.
    words = 0
    prev_g = -1
    prev_full = False
    for g in sorted(gcnt):
        if g > prev_g + 1:
            words += 1  # zero fill stretch
            prev_full = False
        if gcnt[g] == G:
            if not prev_full or g != prev_g + 1:
                words += 1
            prev_full = True
        else:
            words += 1
            prev_full = False
        prev_g = g
    ngroups = (U + G - 1) // G
    if prev_g < ngroups - 1:
        words += 1  # trailing zero fill
    return dict(n=n, raw=U / n, roar=roar / n, roarrun=roarrun / n,
                var=var_bits / n, gam=gam_bits / n, wah=32 * words / n,
                bitmap_frac=bitmap_frac,
                runs=sum(runstart.values()))


def uniform(d, rng):
    n = int(U * d)
    if n <= U // 2:
        return sorted(rng.sample(range(U), n))
    comp = set(rng.sample(range(U), U - n))
    return [i for i in range(U) if i not in comp]


def blocks(d, length):
    n = int(U * d)
    period = int(length / d)
    elems = []
    pos = 0
    while len(elems) < n and pos < U:
        elems.extend(range(pos, min(pos + length, U)))
        pos += period
    return elems[:n]


def chunk_skew(rng):
    elems = []
    for c in range(0, U // CH, 2):
        elems.extend(sorted(rng.sample(range(c * CH, (c + 1) * CH),
                                       int(CH * 0.02))))
    return elems


def run(label, gen, reps):
    rows = [sizes(gen(random.Random(2000 + r))) for r in range(reps)]
    def agg(k):
        vals = [r[k] for r in rows]
        return statistics.mean(vals), (statistics.stdev(vals) if reps > 1 else 0.0)
    parts = []
    for k in ("raw", "roar", "roarrun", "var", "gam", "wah"):
        m, s = agg(k)
        parts.append(f"{k}={m:.4f}(sd{s:.4f})")
    bf, _ = agg("bitmap_frac")
    print(f"{label} n={rows[0]['n']} reps={reps} " + " ".join(parts)
          + f" bitmap_frac={bf:.3f} runs={rows[0]['runs']}", flush=True)


def main():
    reps_small = max(1, int(4 * SCALE))
    reps_big = max(1, int(2 * SCALE))
    for d in (0.0001, 0.001, 0.01, 0.0625):
        run(f"uniform d={d}", lambda rng, d=d: uniform(d, rng), reps_small)
    for d in (0.25, 0.5, 0.9):
        run(f"uniform d={d}", lambda rng, d=d: uniform(d, rng), reps_big)
    run("block d=0.01 L=1000", lambda rng: blocks(0.01, 1000), 1)
    run("block d=0.01 L=10", lambda rng: blocks(0.01, 10), 1)
    run("chunkskew d~0.01", chunk_skew, reps_small)


if __name__ == "__main__":
    main()
