"""exp348: A-ES key collapse in float32 + heterogeneous tiny weights (Unc348).

Setup as exp346: one item w=1, 999 tiny items, k=10, reps=4000.
Float32 keys via array('f') rounding of float64 keys (zero iff below
~2^-150, i.e. -ln u > 104*w). Boundary = inclusion 0.5 crossing in log w.
Heterogeneous: half tiny w=1e-6, half 1.9e-5 (mean 1e-5), order matters
under index tie-breaking. Log-key and random-tie controls.
Inclusion = fraction of reps where a specified tiny item is in top-k.
SE at reps=4000 <= 0.008.
"""
import math, random, statistics
from array import array

REPS = 4000
K = 10
NTINY = 999

def topk_indices(keys, k=K):
    return sorted(range(len(keys)), key=lambda i: (-keys[i], i))[:k]

def run(weights, mode, reps=REPS, seed=348, track=(1,)):
    """weights[0] is big item. mode: f64/f32/log/f32rand. Returns dict
    track index -> inclusion rate, plus mean nonzero tiny count (f32/f64)."""
    rng = random.Random(seed)
    hits = {i: 0 for i in track}
    group_hits = [0, 0]  # tiny index<=500 vs >500 selected count
    nonzero = 0
    for _ in range(reps):
        if mode == "log":
            keys = [math.log(rng.random() or 1e-300) / w for w in weights]
        else:
            keys = [(rng.random() or 1e-300) ** (1.0 / w) for w in weights]
            if mode in ("f32", "f32rand"):
                keys = list(array("f", keys))
            nonzero += sum(1 for x in keys[1:] if x > 0)
        if mode == "f32rand":
            order = list(range(len(keys))); rng.shuffle(order)
            sel = sorted(order, key=lambda i: -keys[i])[:K]
        else:
            sel = topk_indices(keys)
        for i in track:
            if i in sel: hits[i] += 1
        for i in sel:
            if 1 <= i <= 500: group_hits[0] += 1
            elif i > 500: group_hits[1] += 1
    out = {i: hits[i] / reps for i in track}
    out["group_rate_first500"] = group_hits[0] / reps / 500
    out["group_rate_last499"] = group_hits[1] / reps / 499
    out["mean_nonzero_tiny"] = nonzero / reps if mode != "log" else None
    return out

def homogeneous(w):
    return [1.0] + [w] * NTINY

def main():
    print("float64 boundary scan (track item1):")
    for w in (3e-6, 1e-5, 1.35e-5, 3e-5, 1e-4):
        r = run(homogeneous(w), "f64", seed=1000 + int(-math.log10(w) * 10))
        print(f"  f64 w={w:g} incl={r[1]:.4f} nonzero={r['mean_nonzero_tiny']:.2f}")
    print("float32 scan:")
    f32 = {}
    for w in (1e-5, 3e-5, 6e-5, 1e-4, 1.5e-4, 3e-4, 1e-3):
        r = run(homogeneous(w), "f32", seed=2000 + int(-math.log10(w) * 10))
        f32[w] = r[1]
        print(f"  f32 w={w:g} incl={r[1]:.4f} nonzero={r['mean_nonzero_tiny']:.2f}")
    # interpolate 0.5 crossing in log w
    ws = sorted(f32)
    for a, b in zip(ws, ws[1:]):
        if f32[a] >= 0.5 >= f32[b]:
            t = (f32[a] - 0.5) / (f32[a] - f32[b])
            wstar = math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
            print(f"  f32 boundary w*~{wstar:.3g} ratio to f64 1.35e-5 = {wstar/1.35e-5:.2f}")
    print("heterogeneous mean1e-5, low-first (500x1e-6 then 499x1.9e-5):")
    w_low_first = [1.0] + [1e-6] * 500 + [1.9e-5] * 499
    r = run(w_low_first, "f64", seed=3001, track=(1, 999))
    print(f"  first(low) incl={r[1]:.4f} last(high) incl={r[999]:.4f} "
          f"group rates low={r['group_rate_first500']:.5f} high={r['group_rate_last499']:.5f} "
          f"nonzero={r['mean_nonzero_tiny']:.2f}")
    print("heterogeneous reversed (499x1.9e-5 then 500x1e-6):")
    w_high_first = [1.0] + [1.9e-5] * 499 + [1e-6] * 500
    r = run(w_high_first, "f64", seed=3002, track=(1, 999))
    print(f"  first(high) incl={r[1]:.4f} last(low) incl={r[999]:.4f} "
          f"group rates first={r['group_rate_first500']:.5f} last={r['group_rate_last499']:.5f}")
    print("log-key control, low-first heterogeneous:")
    r = run(w_low_first, "log", seed=3003, track=(1, 999))
    print(f"  first(low) incl={r[1]:.4f} last(high) incl={r[999]:.4f} "
          f"group rates low={r['group_rate_first500']:.5f} high={r['group_rate_last499']:.5f}")
    print("float32 random tie-break w=1e-9:")
    r = run(homogeneous(1e-9), "f32rand", seed=3004)
    print(f"  incl={r[1]:.4f} nonzero={r['mean_nonzero_tiny']:.2f}")

if __name__ == "__main__":
    main()
