"""exp378: LSM + Bloom filter (follow-up, Uncertainty377).

Reuses exp375 engines (tiered / leveled, F=1000, ops=120000).
At each flush, enumerate runs newest-first and compute, for f=0.01:
  absent expected probes = R*f          (R = run count)
  present expected probes = 1 + j*f     (j = runs newer than the newest
                                         run containing the key, sampled
                                         over live keys)
  no-Bloom present probes = j+1, absent = R
  largest-run-only Bloom absent = (R-1)+f, present by position formula
  filter space tax = stored_versions * bits_per_version / live,
  bits_per_version = -ln f/(ln2)^2 = 9.585 (f=0.001: 14.378)
Centres script-checked: absent 4.85*.01=.0485 / 4.22*.01=.0422 (exp375
read_mean), T10 tiered runs (T-1)/2*log_T(120)=9.36, bits/live from
exp375 space_mean/end. Alternative: largest-run-only Bloom.
Robustness: T=10, delete workload, f=0.001. Final structure gets a
real Bloom (m/n=10 bits, k=7, double hashing) queried with never-
inserted keys for the actual FP rate and P(>=2 runs FP).
Adversarial note: expected probes use mean run count; FP is
deterministic per key, so a hot absent key repeats its FP cost --
the mean hides that concentration. Filter rebuild cost on compaction
is not counted in WA here.
"""
import importlib.util, math, os, random, statistics, sys
from pathlib import Path

SCALE = float(os.environ.get("SCALE", "1"))
_spec = importlib.util.spec_from_file_location(
    "exp375_lsm_compaction",
    Path(__file__).parent / "exp375_lsm_compaction.py")
e375 = importlib.util.module_from_spec(_spec)
sys.modules["exp375_lsm_compaction"] = e375
_spec.loader.exec_module(e375)

BITS = {0.01: -math.log(0.01) / math.log(2) ** 2,
        0.001: -math.log(0.001) / math.log(2) ** 2}


def runs_newest_first(eng, policy):
    if policy == "tiered":
        out = []
        for lv in eng.levels:            # level 0 newest
            out.extend(reversed(lv))     # within level: newest last
        return out
    out = list(reversed(eng.l0))
    out.extend(d for d in eng.levels if d)
    return out


def present_j(runs, key):
    for j, run in enumerate(runs):
        if key in run:
            return j
    return None


def largest_only_present(j, L):
    """Probes when only run L (largest) has a Bloom filter, f=0.01."""
    if j < L:
        return j + 1
    if j == L:
        return L + 1
    return L + 0.01 + (j - L)


def run_bloom(policy, ops_list, T, F, universe, seed=7):
    eng = e375.Tiered(T) if policy == "tiered" else e375.Leveled(T, F, universe)
    live, buf, rng = set(), {}, random.Random(seed)
    samples = {k: [] for k in ("R", "absent", "present", "present_nobloom",
                               "largest_absent", "largest_present",
                               "largest_share", "bits_live", "bits_live_f001",
                               "space")}
    for i, (k, is_del) in enumerate(ops_list):
        buf[k] = is_del
        if is_del:
            live.discard(k)
        else:
            live.add(k)
        if len(buf) >= F or i == len(ops_list) - 1:
            eng.flush(buf); buf = {}
            if not live:
                continue
            runs = runs_newest_first(eng, policy)
            R = len(runs)
            stored = sum(len(r) for r in runs)
            L = max(range(R), key=lambda j: len(runs[j]))
            keys = rng.sample(sorted(live), min(2000, len(live)))
            js = [present_j(runs, key) for key in keys]
            js = [j for j in js if j is not None]
            samples["R"].append(R)
            samples["absent"].append(R * 0.01)
            samples["present"].append(statistics.mean(1 + j * 0.01 for j in js))
            samples["present_nobloom"].append(statistics.mean(j + 1 for j in js))
            samples["largest_absent"].append((R - 1) + 0.01)
            samples["largest_present"].append(
                statistics.mean(largest_only_present(j, L) for j in js))
            samples["largest_share"].append(len(runs[L]) / stored)
            samples["bits_live"].append(stored * BITS[0.01] / len(live))
            samples["bits_live_f001"].append(stored * BITS[0.001] / len(live))
            samples["space"].append(stored / len(live))
    out = {k: statistics.mean(v) for k, v in samples.items()}
    out["bits_live_end"] = samples["bits_live"][-1]
    out["space_end"] = samples["space"][-1]
    out["R_end"] = samples["R"][-1]
    out["runs_final"] = runs_newest_first(eng, policy)
    return out


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & (2 ** 64 - 1)
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & (2 ** 64 - 1)
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & (2 ** 64 - 1)
    return x ^ (x >> 31)


def real_bloom_fp(runs, absent_keys, bits_per=10, k=7):
    """Actual FP rate per run and P(>=2 runs FP) for absent keys."""
    filters = []
    for run in runs:
        m = max(64, bits_per * len(run))
        bits = bytearray(m)
        for key in run:
            h1, h2 = splitmix64(key), splitmix64(key ^ 0xA5A5A5A5)
            for i in range(k):
                bits[(h1 + i * h2) % m] = 1
        filters.append((m, bits))
    fp_counts = [0] * len(runs)
    ge2 = 0
    for key in absent_keys:
        h1, h2 = splitmix64(key), splitmix64(key ^ 0xA5A5A5A5)
        hits = 0
        for idx, (m, bits) in enumerate(filters):
            if all(bits[(h1 + i * h2) % m] for i in range(k)):
                fp_counts[idx] += 1
                hits += 1
        if hits >= 2:
            ge2 += 1
    n = len(absent_keys)
    return [c / n for c in fp_counts], ge2 / n


def main():
    ops_n = int(120000 * SCALE) or 12000
    F = 1000
    print(f"ops={ops_n} F={F} bits/ver f.01={BITS[0.01]:.3f} f.001={BITS[0.001]:.3f}")
    for kind, Ts in (("uniform", (4, 10)), ("delete", (4,))):
        ops_list, U = e375.gen_ops(kind, ops_n, random.Random(42))
        for T in Ts:
            for policy in ("tiered", "leveled"):
                r = run_bloom(policy, ops_list, T, F, U)
                print(f"{kind} T={T} {policy}: R={r['R']:.2f} absent={r['absent']:.4f} "
                      f"present={r['present']:.4f} present_nobloom={r['present_nobloom']:.3f} "
                      f"largest_absent={r['largest_absent']:.3f} largest_present={r['largest_present']:.3f} "
                      f"largest_share={r['largest_share']:.3f} bits_live={r['bits_live']:.2f} "
                      f"bits_live_end={r['bits_live_end']:.2f} bits_f001={r['bits_live_f001']:.2f} "
                      f"space={r['space']:.3f} space_end={r['space_end']:.3f}")
                if kind == "uniform" and T == 4:
                    absent = list(range(U, U + 20000))
                    fps, ge2 = real_bloom_fp(r["runs_final"], absent)
                    print(f"  realBloom {policy}: runs_end={r['R_end']} "
                          f"fp_per_run={[round(v,4) for v in fps]} "
                          f"fp_mean={statistics.mean(fps):.4f} P_ge2={ge2:.4f}")


if __name__ == "__main__":
    main()
