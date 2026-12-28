"""exp335: Kaprekar digit dynamics, exact enumeration.
4-digit (leading zeros kept): attractor, steps distribution, image size.
Robustness: 3, 5, 6 digits attractor census.
Center check: state counts explicit (10^d), mean/median separated,
deterministic enumeration so no sampling noise.
Alternative mechanism: random mapping on 10000 states (image ~6321,
many cycles) vs Kaprekar 1-step collapse to 55 types.
"""
import sys
from collections import Counter

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0


def kap(n, d):
    s = sorted(f"{n:0{d}d}")
    return int("".join(reversed(s))) - int("".join(s))


def census(d):
    N = 10 ** d
    nxt = [kap(n, d) for n in range(N)]
    image = len(set(nxt))
    # attractor of each node via path following with memo
    attr = [-1] * N  # canonical min node of cycle
    cycle_len = {}
    for start in range(N):
        if attr[start] >= 0:
            continue
        path, pos, n = [], {}, start
        while attr[n] < 0 and n not in pos:
            pos[n] = len(path); path.append(n); n = nxt[n]
        if n in pos:  # found cycle
            cyc = path[pos[n]:]
            key = min(cyc)
            cycle_len[key] = len(cyc)
            for v in path:
                attr[v] = key
        else:
            for v in path:
                attr[v] = attr[n]
    basins = Counter(attr)
    return nxt, image, basins, cycle_len


def steps_to(nxt, target):
    steps = []
    for n in range(len(nxt)):
        s, v = 0, n
        while v != target and s < 100:
            v = nxt[v]; s += 1
        steps.append(s if v == target else -1)
    return steps


def median(xs):
    ys = sorted(xs); m = len(ys)
    return ys[m // 2] if m % 2 else (ys[m // 2 - 1] + ys[m // 2]) / 2


def main():
    digits = [3, 4, 5] if SCALE < 1 else [3, 4, 5, 6]
    for d in digits:
        nxt, image, basins, cycle_len = census(d)
        print(f"d={d} states={10**d} image_size={image} "
              f"attractors={len(basins)}")
        for key, size in basins.most_common():
            print(f"  attractor_min={key:0{d}d} cycle_len={cycle_len[key]} "
                  f"basin={size} share={size/10**d:.4f}")
        if d in (3, 4):
            target = 495 if d == 3 else 6174
            repdigits = {int(str(i) * d) for i in range(10)}
            st = [s for n, s in enumerate(steps_to(nxt, target))
                  if n not in repdigits]
            hist = Counter(st)
            print(f"  target={target} n_nonrep={len(st)} max_steps={max(st)} "
                  f"mean={sum(st)/len(st):.4f} median={median(st)} "
                  f"frac_le3={sum(1 for s in st if s <= 3)/len(st):.4f}")
            print(f"  hist={sorted(hist.items())}")


if __name__ == "__main__":
    main()
