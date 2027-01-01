#!/usr/bin/env python3
"""exp751: Game of Life soup ash density vs mean-field map.

Whole grid as one big int. Dead boundary: stride W+2 with zero padding
columns, state masked each generation. Ash = cycle detected by exact
state repeat; ash density = mean density over the cycle, stabilization
generation = cycle start.
"""
import random
import statistics
from math import comb

LIFE_B, LIFE_S = {3}, {2, 3}
HIGHLIFE_B, HIGHLIFE_S = {3, 6}, {2, 3}


def mean_field(p):
    """Independent-cell map: P(birth or survive) with Binomial(8,p) neighbours."""
    return (comb(8, 3) * p**3 * (1 - p) ** 5
            + p * (comb(8, 2) * p**2 * (1 - p) ** 6
                   + comb(8, 3) * p**3 * (1 - p) ** 5))


def _count_planes(planes, mask):
    bits = [0, 0, 0, 0]
    for pl in planes:
        carry = pl
        for i in range(4):
            new_carry = bits[i] & carry
            bits[i] ^= carry
            carry = new_carry
    return bits


def _eq(bits, k, mask):
    out = mask
    for i in range(4):
        out &= bits[i] if (k >> i) & 1 else ~bits[i]
    return out & mask


_MASKS = {}


def _mask(W, H):
    if (W, H) not in _MASKS:
        stride = W + 2
        row_mask = ((1 << W) - 1) << 1
        m = 0
        for y in range(H):
            m |= row_mask << (y * stride)
        _MASKS[(W, H)] = m
    return _MASKS[(W, H)]


def step_dead(state, W, H, birth, survive):
    stride = W + 2
    mask = _mask(W, H)
    s = state & mask
    planes = [s << 1, s >> 1, s << stride, s >> stride,
              s << (stride + 1), s << (stride - 1),
              s >> (stride - 1), s >> (stride + 1)]
    bits = _count_planes(planes, mask)
    nxt = 0
    for k in birth:
        nxt |= _eq(bits, k, mask) & ~s
    for k in survive:
        nxt |= _eq(bits, k, mask) & s
    return nxt & mask


def soup_state(rng, W, H, p):
    """Exact-count soup: round(p*W*H) live cells uniformly placed."""
    stride = W + 2
    cells = rng.sample(range(W * H), round(p * W * H))
    state = 0
    for c in cells:
        y, x = divmod(c, W)
        state |= 1 << (y * stride + x + 1)
    return state


def run_soup(rng, W, H, p, birth, survive, cap=3000):
    state = soup_state(rng, W, H, p)
    seen = {}
    densities = []
    gen = 0
    while gen <= cap:
        if state in seen:
            start = seen[state]
            ash = statistics.fmean(densities[start:gen])
            return ash, start, gen - start, True
        seen[state] = gen
        densities.append(state.bit_count() / (W * H))
        state = step_dead(state, W, H, birth, survive)
        gen += 1
    return densities[-1], cap, 0, False


def summarize(label, results):
    ash = [r[0] for r in results]
    stab = [r[1] for r in results if r[3]]
    frac = len(stab) / len(results)
    se = statistics.pstdev(ash) / len(ash) ** 0.5
    print(f"{label}: reps={len(results)} ash_mean={statistics.fmean(ash):.5f} "
          f"ash_median={statistics.median(ash):.5f} ash_se={se:.5f} "
          f"mean/median={statistics.fmean(ash)/statistics.median(ash):.4f} "
          f"stabilized_frac={frac:.3f}", flush=True)
    if stab:
        ss = sorted(stab)
        print(f"  stab_gen mean={statistics.fmean(stab):.1f} "
              f"median={statistics.median(stab):.1f} "
              f"p90={ss[int(0.9*len(ss))]} max={ss[-1]} "
              f"mean/median={statistics.fmean(stab)/statistics.median(stab):.3f}",
              flush=True)
    return statistics.fmean(ash)


def main():
    print("mean-field map: f(0.1)=%.4f f(0.2)=%.4f f(0.5)=%.4f f(0.8)=%.4f"
          % (mean_field(0.1), mean_field(0.2), mean_field(0.5), mean_field(0.8)))
    for p0 in (0.1, 0.2, 0.3, 0.5, 0.8):
        p = p0
        for _ in range(300):
            p = mean_field(p)
        print(f"  mean-field iterate p0={p0} -> {p:.6f}")
    rng = random.Random(751001)
    W = H = 128
    means = {}
    for p in (0.1, 0.2, 0.3, 0.5, 0.8):
        res = [run_soup(rng, W, H, p, LIFE_B, LIFE_S) for _ in range(80)]
        means[p] = summarize(f"Life p={p}", res)
    sub = [means[p] for p in (0.2, 0.3, 0.5, 0.8)]
    print(f"ash max/min over p0.2-0.8 = {max(sub)/min(sub):.3f}")
    print(f"mean-field fixed / ash(p0.5) = {0.446374/means[0.5]:.2f}")
    res = [run_soup(rng, W, H, 0.5, HIGHLIFE_B, HIGHLIFE_S) for _ in range(80)]
    hl = summarize("HighLife p=0.5", res)
    print(f"HighLife/Life ash ratio = {hl/means[0.5]:.3f}")


if __name__ == "__main__":
    main()
