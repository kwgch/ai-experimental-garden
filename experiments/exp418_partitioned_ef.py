"""追試418 (Uncertainty417): partitioned Elias-Fano はクラスタ税をどこまで縮めるか。

均質クラスタ混合 / 二regime / バースト(セグメント長掃引) / 一様。
ブロック長 B 掃引、overhead 64bit/block、アクセス走査words平均も測る。
"""
import math
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))
OVERHEAD = 64


def ef_bits(vals):
    n = len(vals)
    span = vals[-1] - vals[0] + 1
    l = max(0, math.floor(math.log2(span / n))) if span >= n else 0
    high = n + (span >> l) + 1
    return high + n * l, l, high


def partitioned(vals, block):
    total = 0
    scan_words = []
    for i in range(0, len(vals), block):
        blk = vals[i:i + block]
        bits, _l, high = ef_bits(blk)
        total += bits + OVERHEAD
        scan_words.append(high / 64 / 2)
    return total / len(vals), statistics.mean(scan_words)


def make(kind, n, rng):
    if kind == "uniform64":
        gaps = [rng.randint(1, 127) for _ in range(n)]
    elif kind == "cluster":
        gaps = [1 if rng.random() < 0.9 else rng.randint(1, 1270)
                for _ in range(n)]
    elif kind == "tworegime":
        gaps = ([rng.randint(1, 7) for _ in range(n // 2)]
                + [rng.randint(1, 2047) for _ in range(n - n // 2)])
    elif kind.startswith("burst"):
        seg = int(kind[5:])
        gaps = []
        while len(gaps) < n:
            dense = int(seg * 0.9)
            gaps += [1] * dense + [rng.randint(1, 1270)
                                    for _ in range(seg - dense)]
        gaps = gaps[:n]
    else:
        raise ValueError(kind)
    vals, x = [], 0
    for g in gaps:
        x += g
        vals.append(x)
    return vals


def main():
    n = max(4000, int(100000 * SCALE))
    reps = 4 if SCALE >= 1 else 2
    print(f"n={n} reps={reps} overhead={OVERHEAD}bit/block")
    for kind in ["cluster", "tworegime", "burst5000", "uniform64",
                 "burst500", "burst50000"]:
        globals_, parts = [], {b: [] for b in (16, 128, 1024, 8192)}
        scans = {b: [] for b in (128, 1024)}
        for rep in range(reps):
            rng = random.Random(418000 + rep * 137 + len(kind))
            v = make(kind, n, rng)
            globals_.append(ef_bits(v)[0] / n)
            for b in parts:
                bits, scan = partitioned(v, b)
                parts[b].append(bits)
                if b in scans:
                    scans[b].append(scan)
        print(kind, f"global={statistics.mean(globals_):.4f}"
              f"(sd{statistics.pstdev(globals_):.4f})",
              " ".join(f"B{b}={statistics.mean(v):.4f}"
                       f"(sd{statistics.pstdev(v):.4f})"
                       for b, v in parts.items()),
              " ".join(f"scan{b}={statistics.mean(v):.2f}"
                       for b, v in scans.items()), flush=True)


if __name__ == "__main__":
    main()
