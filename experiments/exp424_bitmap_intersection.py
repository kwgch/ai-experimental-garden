"""exp424 (追試, Uncertainty423): 集合交差のopsは密度の非対称性でどう分離するか。

U=2^22。merge / galloping / Roaring型container交差(array-arrayはmerge、
array-bitmapはprobe、bitmap-bitmapは1024語、container overhead別計上) /
WAH語マージ / raw bitmap AND / hash probe を実集合で計数し ops/|small|。
代替機構: gallopingが非対称密度で最良。
頑健性: 相関(共通核90%)、chunk-skew。
"""
import os
import random
import statistics
from collections import Counter

SCALE = float(os.environ.get("SCALE", "1"))
U = 1 << 22
CH = 65536
G = 31


def wah_words(elems):
    gcnt = Counter(e // G for e in elems)
    words = 0
    prev_g = -1
    prev_full = False
    for g in sorted(gcnt):
        if g > prev_g + 1:
            words += 1
            prev_full = False
        if gcnt[g] == G:
            if not prev_full or g != prev_g + 1:
                words += 1
            prev_full = True
        else:
            words += 1
            prev_full = False
        prev_g = g
    if prev_g < (U + G - 1) // G - 1:
        words += 1
    return words


def merge_steps(a, b):
    i = j = steps = 0
    while i < len(a) and j < len(b):
        steps += 1
        if a[i] == b[j]:
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return steps


def gallop_ops(small, big):
    ops = 0
    lo = 0
    n = len(big)
    for a in small:
        if lo >= n:
            break
        step = 1
        hi = lo
        while hi < n and big[hi] < a:
            ops += 1
            lo = hi
            hi += step
            step *= 2
        hi = min(hi, n - 1)
        ops += 1
        left, right = lo, hi
        found = False
        while left <= right:
            ops += 1
            mid = (left + right) // 2
            if big[mid] == a:
                lo = mid + 1
                found = True
                break
            if big[mid] < a:
                left = mid + 1
            else:
                right = mid - 1
        if not found:
            lo = left
    return ops


def analyze(a_list, b_list):
    set_b = set(b_list)
    out = sum(1 for a in a_list if a in set_b)
    ca = Counter(e // CH for e in a_list)
    cb = Counter(e // CH for e in b_list)
    # chunk内の要素列 (array-array merge用)
    chunks_a = {}
    for e in a_list:
        chunks_a.setdefault(e // CH, []).append(e)
    chunks_b = {}
    for e in b_list:
        chunks_b.setdefault(e // CH, []).append(e)
    roar = 0
    chunk_pairs = 0
    for c in set(ca) | set(cb):
        chunk_pairs += 1
        a, b = ca.get(c, 0), cb.get(c, 0)
        if a > 4096 and b > 4096:
            roar += CH // 64
        elif a > 4096 or b > 4096:
            roar += min(a, b)
        else:
            roar += merge_steps(chunks_a.get(c, []), chunks_b.get(c, []))
    small, big = (a_list, b_list) if len(a_list) <= len(b_list) else (b_list, a_list)
    return dict(out=out, merge=merge_steps(a_list, b_list),
                gallop=gallop_ops(small, big), roar=roar,
                roar_oh=roar + 16 * chunk_pairs,
                wah=wah_words(a_list) + wah_words(b_list),
                raw=U // 64, probe=len(small), small=len(small))


def sample(d, rng):
    n = int(U * d)
    if n <= U // 2:
        return sorted(rng.sample(range(U), n))
    comp = set(rng.sample(range(U), U - n))
    return [i for i in range(U) if i not in comp]


def report(label, rows):
    parts = []
    for k in ("merge", "gallop", "roar", "roar_oh", "wah", "raw", "probe"):
        vals = [r[k] / r["small"] for r in rows]
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        parts.append(f"{k}={m:.3f}(sd{s:.3f})")
    out = statistics.mean([r["out"] / r["small"] for r in rows])
    print(f"{label} small={rows[0]['small']} reps={len(rows)} out/small={out:.3f} "
          + " ".join(parts), flush=True)


def main():
    reps = max(1, int(3 * SCALE))
    pairs = [(0.001, 0.001), (0.001, 0.1), (0.001, 0.5), (0.01, 0.01),
             (0.01, 0.25), (0.0625, 0.0625), (0.1, 0.5), (0.25, 0.25)]
    for da, db in pairs:
        rows = []
        for r in range(reps):
            rng = random.Random(5000 + r)
            rows.append(analyze(sample(da, rng), sample(db, rng)))
        report(f"dA={da} dB={db}", rows)
    # 頑健性: 相関 (共通核0.009 + 独立0.001)
    rows = []
    for r in range(reps):
        rng = random.Random(6000 + r)
        core = sample(0.009, rng)
        a = sorted(set(core) | set(sample(0.001, rng)))
        b = sorted(set(core) | set(sample(0.001, rng)))
        rows.append(analyze(a, b))
    report("corr90 d~0.01", rows)
    # 頑健性: chunk-skew (偶数chunkに局所密度0.02、全体0.01)
    def skew(rng):
        elems = []
        for c in range(0, U // CH, 2):
            elems += sorted(rng.sample(range(c * CH, (c + 1) * CH), int(CH * 0.02)))
        return elems
    rows = []
    for r in range(reps):
        rng = random.Random(7000 + r)
        rows.append(analyze(skew(rng), skew(rng)))
    report("chunk-skew d=0.01", rows)


if __name__ == "__main__":
    main()
