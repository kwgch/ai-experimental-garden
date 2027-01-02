"""exp817: ECA damage spreading (transfer F x J).

Ring of width W as a Python int bitset (bit i = cell i).
Flip cell 0 of a random initial config, evolve both copies t steps
under an elementary CA rule, measure Hamming damage.
Linear rules (90, 150): damage is background-independent (superposition).
Rule 30 (nonlinear): damage spreads inside the light cone.
"""
import random
import statistics


def rotl(x, k, W, mask):
    k %= W
    if k == 0:
        return x & mask
    return ((x << k) | (x >> (W - k))) & mask


def step(x, rule, W, mask):
    L = rotl(x, 1, W, mask)        # L_i = x_{i-1}
    C = x
    R = rotl(x, W - 1, W, mask)    # R_i = x_{i+1}
    out = 0
    for pat in range(8):
        if (rule >> pat) & 1:
            term = mask
            term &= L if (pat >> 2) & 1 else (~L & mask)
            term &= C if (pat >> 1) & 1 else (~C & mask)
            term &= R if pat & 1 else (~R & mask)
            out |= term
    return out & mask


def evolve(x, rule, W, t):
    mask = (1 << W) - 1
    for _ in range(t):
        x = step(x, rule, W, mask)
    return x


def damage_count(x0, rule, W, t, flip=0):
    y0 = x0 ^ (1 << flip)
    return (evolve(x0, rule, W, t) ^ evolve(y0, rule, W, t)).bit_count()


def outside_cone_damage(x0, rule, W, t, flip=0):
    y0 = x0 ^ (1 << flip)
    d = evolve(x0, rule, W, t) ^ evolve(y0, rule, W, t)
    cone = 0
    for i in range(W):
        if min((i - flip) % W, (flip - i) % W) <= t:
            cone |= 1 << i
    return (d & ~cone).bit_count()


def random_config(W, p, rng):
    if p == 0.5:
        return rng.getrandbits(W)
    x = 0
    for i in range(W):
        if rng.random() < p:
            x |= 1 << i
    return x


def run(rule, W, t, p, reps, rng):
    counts = []
    outside = 0
    for _ in range(reps):
        x0 = random_config(W, p, rng)
        counts.append(damage_count(x0, rule, W, t))
        if outside == 0:
            outside = max(outside, outside_cone_damage(x0, rule, W, t))
    fracs = [c / W for c in counts]
    return {
        "rule": rule, "W": W, "t": t, "p": p, "reps": reps,
        "count_mean": statistics.fmean(counts),
        "count_median": statistics.median(counts),
        "count_min": min(counts), "count_max": max(counts),
        "frac_mean": statistics.fmean(fracs),
        "frac_median": statistics.median(fracs),
        "frac_sd": statistics.pstdev(fracs),
        "outside_max": outside,
    }


def show(r):
    print(
        f"rule{r['rule']} W{r['W']} t{r['t']} p{r['p']} reps{r['reps']}: "
        f"count mean={r['count_mean']:.3f} median={r['count_median']} "
        f"min={r['count_min']} max={r['count_max']} | "
        f"frac mean={r['frac_mean']:.4f} median={r['frac_median']:.4f} "
        f"sd={r['frac_sd']:.4f} | outside_cone_max={r['outside_max']}",
        flush=True,
    )


def main():
    rng = random.Random(817)
    for rule in (90, 150, 30):
        show(run(rule, 401, 100, 0.5, 2000, rng))
    # robustness: wider ring, sparser background
    show(run(30, 801, 100, 0.5, 1000, rng))
    show(run(90, 801, 100, 0.5, 200, rng))
    show(run(30, 401, 100, 0.2, 2000, rng))


if __name__ == "__main__":
    main()
