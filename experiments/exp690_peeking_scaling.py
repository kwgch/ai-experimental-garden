"""Exp690: peeking inflation vs horizon, and Pocock/OBF boundary calibration."""
import math
import random
import sys

CRIT = 1.959964


def quantile(sorted_vals, q):
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def horizon(reps=8000, seed=6901, n_max=5000):
    rng = random.Random(seed)
    gauss = rng.gauss
    sqrt_n = [0.0] + [math.sqrt(n) for n in range(1, n_max + 1)]
    counts = {"by50": 0, "by500": 0, "by5000": 0,
              "start2": 0, "start10": 0, "start100": 0}
    for _ in range(reps):
        s = 0.0
        flags = dict.fromkeys(counts, False)
        for n in range(1, n_max + 1):
            s += gauss(0.0, 1.0)
            if n < 2 or abs(s) <= CRIT * sqrt_n[n]:
                continue
            flags["start2"] = True
            if n >= 10:  # horizon rates use the same n_min=10 as exp689
                if n <= 50:
                    flags["by50"] = True
                if n <= 500:
                    flags["by500"] = True
                    flags["start10"] = True
                    if n >= 100:
                        flags["start100"] = True
                flags["by5000"] = True
        for k, v in flags.items():
            counts[k] += v
    return {k: (v / reps, math.sqrt((v / reps) * (1 - v / reps) / reps))
            for k, v in counts.items()}


def calibrate(reps=30000, seed=6902, n_min=10, n_max=500):
    rng = random.Random(seed)
    gauss = rng.gauss
    sqrt_n = [0.0] + [math.sqrt(n) for n in range(1, n_max + 1)]
    m_pocock, m_obf = [], []
    for _ in range(reps):
        s = 0.0
        mp = mo = 0.0
        for n in range(1, n_max + 1):
            s += gauss(0.0, 1.0)
            if n >= n_min:
                mp = max(mp, abs(s) / sqrt_n[n])
                mo = max(mo, abs(s))
        m_pocock.append(mp)
        m_obf.append(mo / math.sqrt(n_max))
    m_pocock.sort()
    m_obf.sort()
    return quantile(m_pocock, 0.95), quantile(m_obf, 0.95)


def validate(c_pocock, c_obf, reps=30000, seed=6903, n_min=10, n_max=500, delta=0.1):
    rng = random.Random(seed)
    gauss = rng.gauss
    sqrt_n = [0.0] + [math.sqrt(n) for n in range(1, n_max + 1)]
    obf_thr = c_obf * math.sqrt(n_max)
    counts = {"pocock_alpha": 0, "obf_alpha": 0,
              "pocock_power": 0, "obf_power": 0, "fixed_power": 0}
    for _ in range(reps):
        s = 0.0
        flags = dict.fromkeys(counts, False)
        for n in range(1, n_max + 1):
            s += gauss(0.0, 1.0)
            if n < n_min:
                continue
            sd = s + delta * n
            if abs(s) > c_pocock * sqrt_n[n]:
                flags["pocock_alpha"] = True
            if abs(s) > obf_thr:
                flags["obf_alpha"] = True
            if abs(sd) > c_pocock * sqrt_n[n]:
                flags["pocock_power"] = True
            if abs(sd) > obf_thr:
                flags["obf_power"] = True
        if abs(s + delta * n_max) > CRIT * sqrt_n[n_max]:
            flags["fixed_power"] = True
        for k, v in flags.items():
            counts[k] += v
    return {k: (v / reps, math.sqrt((v / reps) * (1 - v / reps) / reps))
            for k, v in counts.items()}


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    h = horizon(reps=max(200, int(8000 * scale)))
    for k, (p, se) in h.items():
        print(f"horizon {k} rate={p:.4f} se={se:.4f}", flush=True)
    c_pocock, c_obf = calibrate(reps=max(200, int(30000 * scale)))
    print(f"c_pocock={c_pocock:.3f} c_obf={c_obf:.3f}", flush=True)
    v = validate(c_pocock, c_obf, reps=max(200, int(30000 * scale)))
    for k, (p, se) in v.items():
        print(f"validate {k} rate={p:.4f} se={se:.4f}", flush=True)


if __name__ == "__main__":
    main()
