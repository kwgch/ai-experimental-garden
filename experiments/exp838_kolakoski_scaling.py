"""exp838: Kolakoski scaling, pattern frequencies, run-length correlation.

Follow-up to exp837.  If consecutive run lengths were independent with
P(length 1)=1/2, each of the six length-3 patterns other than 111/222
would have frequency exactly 1/6 (count per run-pair / mean pair length
3).  Deviations measure run-length correlation.  Prefix deviation
max|#1-n/2| growth exponent vs iid 0.5.
"""
import importlib.util
import math
import pathlib
import statistics
import sys
from collections import Counter

_spec = importlib.util.spec_from_file_location(
    "exp837_kolakoski",
    pathlib.Path(__file__).with_name("exp837_kolakoski.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("exp837_kolakoski", _mod)
_spec.loader.exec_module(_mod)
generate = _mod.generate

CHECKPOINTS = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000,
               30_000_000]


def scaling(n=30_000_000):
    seq, lengths, max_dev, cp_max = generate(n, checkpoints=CHECKPOINTS)
    freqs = {cp: seq[:cp].count(1) / cp for cp in CHECKPOINTS}
    xs = [math.log(cp) for cp in CHECKPOINTS]
    ys = [math.log(cp_max[cp]) for cp in CHECKPOINTS]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / sum((x - mx) ** 2 for x in xs))
    # length-3 pattern frequencies (exact overlapping count)
    pat = Counter(zip(seq, seq[1:], seq[2:]))
    total = sum(pat.values())
    patterns = {"".join(map(str, k)): v / total for k, v in sorted(pat.items())}
    six = [v for k, v in patterns.items() if k not in ("111", "222")]
    # consecutive run-length correlation from pair counts
    pairs = Counter(zip(lengths, lengths[1:]))
    npairs = sum(pairs.values())
    ex = sum(a * c for (a, b), c in pairs.items()) / npairs
    ey = sum(b * c for (a, b), c in pairs.items()) / npairs
    exy = sum(a * b * c for (a, b), c in pairs.items()) / npairs
    vx = sum(a * a * c for (a, b), c in pairs.items()) / npairs - ex ** 2
    vy = sum(b * b * c for (a, b), c in pairs.items()) / npairs - ey ** 2
    run_corr = (exy - ex * ey) / math.sqrt(vx * vy)
    # block sd ratio vs block size
    ratios = {}
    for B in (10_000, 100_000, 1_000_000):
        if B > n:
            continue
        blocks = [seq[i:i + B].count(1) / B for i in range(0, n - B + 1, B)]
        ratios[B] = statistics.pstdev(blocks) / (0.5 / math.sqrt(B))
    return {
        "freqs": freqs,
        "cp_max_dev": cp_max,
        "dev_slope": slope,
        "patterns": patterns,
        "pattern_spread": max(six) - min(six),
        "run_length_corr": run_corr,
        "block_sd_ratios": ratios,
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = scaling()
    print("exp838 scaling N=30M")
    for cp in CHECKPOINTS:
        print(f"  N={cp} freq1={r['freqs'][cp]:.6f} "
              f"max_dev={r['cp_max_dev'][cp]:.1f} "
              f"max_dev/sqrtN={r['cp_max_dev'][cp] / math.sqrt(cp):.4f}")
    print(f"  dev_slope = {r['dev_slope']:.4f}")
    for k, v in r["patterns"].items():
        print(f"  pattern {k} = {v:.6f}")
    print(f"  pattern_spread = {r['pattern_spread']:.6f}")
    print(f"  run_length_corr = {r['run_length_corr']:.4f}")
    for B, ratio in r["block_sd_ratios"].items():
        print(f"  block {B} sd_ratio_iid = {ratio:.4f}")
    print(f"elapsed {time.time() - t0:.1f}s")
