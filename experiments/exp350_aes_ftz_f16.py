"""exp350: A-ES collapse boundary under flush-to-zero / float16 / bf16
(Uncertainty350). Setup as exp346/348: w=1 item + 999 tiny, k=10,
track first tiny item inclusion (true ~0.009), index tie-breaking.
Modes emulate real rounding: f32ftz (array('f') then zero subnormals),
f16 (struct 'e'), f16ftz, bf16 (truncate f32 bits to 16).
Threshold T = -ln(smallest positive that survives rounding):
f64 744, f32 104, f32ftz 87.3, f16 16.6, f16ftz 9.70, bf16 92.9.
Boundary prediction: w* proportional to 1/T.
Heterogeneous test: half 1e-6 / half 2.61e-5 (low first) has the same
expected nonzero count as homogeneous 1.35e-5 in f64.
SE at reps=3000 <= 0.0092.
"""
import math, random, struct
from array import array

REPS = 3000
K = 10
NTINY = 999


def convert(keys, mode):
    if mode == "f64":
        return keys
    if mode in ("f32", "f32ftz", "bf16"):
        ks = list(array("f", keys))
        if mode == "f32ftz":
            ks = [0.0 if 0.0 < x < 2.0 ** -126 else x for x in ks]
        elif mode == "bf16":
            out = []
            for x in ks:
                bits = struct.unpack("<I", struct.pack("<f", x))[0]
                out.append(struct.unpack("<f", struct.pack("<I", bits & 0xFFFF0000))[0])
            ks = out
        return ks
    if mode in ("f16", "f16ftz"):
        ks = [struct.unpack("<e", struct.pack("<e", x))[0] for x in keys]
        if mode == "f16ftz":
            ks = [0.0 if 0.0 < x < 2.0 ** -14 else x for x in ks]
        return ks
    raise ValueError(mode)


def run(weights, mode, reps=REPS, seed=350):
    rng = random.Random(seed)
    hits = 0
    nonzero = 0
    for _ in range(reps):
        keys = [(rng.random() or 1e-300) ** (1.0 / w) for w in weights]
        keys = convert(keys, mode)
        nonzero += sum(1 for x in keys[1:] if x > 0)
        sel = sorted(range(len(keys)), key=lambda i: (-keys[i], i))[:K]
        if 1 in sel:
            hits += 1
    return hits / reps, nonzero / reps


def homogeneous(w):
    return [1.0] + [w] * NTINY


def boundary(scan):
    ws = sorted(scan)
    for a, b in zip(ws, ws[1:]):
        if scan[a] >= 0.5 >= scan[b]:
            t = (scan[a] - 0.5) / (scan[a] - scan[b])
            return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
    return None


def main(scale=1.0):
    reps = REPS if scale >= 1 else 300
    scans = {
        "f32ftz": (5e-5, 8e-5, 1e-4, 1.3e-4, 2e-4, 3e-4),
        "f16": (1e-4, 2e-4, 4e-4, 6e-4, 9e-4, 1.5e-3),
        "f16ftz": (2e-4, 4e-4, 7e-4, 1e-3, 1.5e-3, 2.5e-3),
        "bf16": (4e-5, 6e-5, 9e-5, 1.3e-4, 2e-4, 3e-4),
    }
    stars = {}
    for mode, ws in scans.items():
        scan = {}
        for i, w in enumerate(ws):
            incl, nz = run(homogeneous(w), mode, reps=reps, seed=10000 + 100*list(scans).index(mode) + i)
            scan[w] = incl
            print(f"  {mode} w={w:g} incl={incl:.4f} nonzero={nz:.2f}", flush=True)
        stars[mode] = boundary(scan)
        print(f"{mode} boundary w*~{stars[mode]:.3g}" if stars[mode] else f"{mode} no crossing")
    if stars.get("f32ftz"):
        print(f"f32ftz/f32(8.2e-5) ratio={stars['f32ftz']/8.2e-5:.3f} (T-ratio pred 1.19)")
    if stars.get("bf16"):
        print(f"bf16/f32 ratio={stars['bf16']/8.2e-5:.3f} (pred 1.12)")
    if stars.get("f16") and stars.get("f16ftz"):
        print(f"f16ftz/f16 ratio={stars['f16ftz']/stars['f16']:.3f} (pred 1.72)")
        print(f"f16 w* / 1/T pred 6.0e-4 = {stars['f16']/6.0e-4:.3f}")
    print("heterogeneous f64 (expected-nonzero matched):")
    incl_a, nz_a = run(homogeneous(1.35e-5), "f64", reps=reps, seed=20001)
    w_het = [1.0] + [1e-6] * 500 + [2.61e-5] * 499
    incl_b, nz_b = run(w_het, "f64", reps=reps, seed=20002)
    print(f"  homog 1.35e-5 incl={incl_a:.4f} nonzero={nz_a:.2f}")
    print(f"  het low-first incl={incl_b:.4f} nonzero={nz_b:.2f} diff={incl_b-incl_a:+.4f}")


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
