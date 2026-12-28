"""exp375: LSM compaction tiered vs leveled.

Model (stated, not a real engine): flush size F=1000 entries, ops=120000.
Tiered: up to T runs per level; T runs merge into one run in the next level.
Leveled: L0 is a tiered buffer of T runs merging into L1; each level>=1 is a
single run with capacity F*T^level; when over capacity, a rotating 1/T
key-range slice is merged into the overlapping slice of the next level
(partial compaction). Merge cost = input entries read+written counted once
per input entry (output size = union, newest wins, tombstones retained).
WA = (flush writes + compaction input entries)/ops.
Space amp = stored entries (incl. tombstones/duplicates)/live keys.
Read amp (negative lookup, no Bloom filter) = runs probed:
tiered = total runs, leveled = L0 runs + nonempty levels.
Centres (script-checked before predicting): L=log4(120)=3.45,
tiered WA~L, leveled WA~T*L/2=6.9, live uniform U=60000 ops=120000
is 60000*(1-e^-2)=51880. Alternative mechanism: WA depends only on T.
Robustness: T=2 and T=10. Workloads paired (same ops both policies).
"""
import os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def gen_ops(kind, ops, rng):
    U = 60000
    if kind == "insert":
        keys = list(range(ops)); rng.shuffle(keys)
        return [(k, False) for k in keys], ops
    out = []
    for _ in range(ops):
        if kind == "uniform":
            out.append((rng.randrange(U), False))
        elif kind == "zipf":  # power skew toward low keys
            out.append((int(U * rng.random() ** 3), False))
        elif kind == "delete":
            out.append((rng.randrange(U), rng.random() < 0.2))
        else:
            raise ValueError(kind)
    return out, U

def merge_dicts(dicts):
    """Newest first. Returns (merged, input_entries)."""
    merged = {}
    total = 0
    for d in reversed(dicts):  # oldest first so newest overwrites
        total += len(d)
        merged.update(d)
    return merged, total

class Tiered:
    def __init__(self, T):
        self.T = T; self.levels = [[]]; self.compaction = 0
    def flush(self, run):
        self.levels[0].append(run)
        lvl = 0
        while len(self.levels[lvl]) >= self.T:
            merged, cost = merge_dicts(list(reversed(self.levels[lvl][:self.T])))
            self.compaction += cost
            self.levels[lvl] = self.levels[lvl][self.T:]
            lvl += 1
            if lvl == len(self.levels):
                self.levels.append([])
            self.levels[lvl].append(merged)
    def stored(self):
        return sum(len(r) for lv in self.levels for r in lv)
    def read_amp(self):
        return sum(len(lv) for lv in self.levels)
    def newest(self):
        out = {}
        for lv in reversed(self.levels):  # deepest (oldest) first
            for r in lv:  # oldest run first, newest overwrites
                out.update(r)
        return out

class Leveled:
    def __init__(self, T, F, universe):
        self.T = T; self.F = F; self.U = universe
        self.l0 = []; self.levels = [dict()]  # levels[0] is L1
        self.compaction = 0; self.slice_ptr = {}
    def _ensure(self, idx):
        while len(self.levels) <= idx:
            self.levels.append(dict())
    def flush(self, run):
        self.l0.append(run)
        if len(self.l0) >= self.T:
            merged, cost = merge_dicts(self.l0 + [self.levels[0]])
            # L0 runs are newer than L1: merge_dicts takes newest first
            self.compaction += cost
            self.levels[0] = merged; self.l0 = []
            self._compact_from(0)
    def _compact_from(self, idx):
        while True:
            cap = self.F * self.T ** (idx + 1)
            if len(self.levels[idx]) <= cap:
                return
            self._ensure(idx + 1)
            # rotating 1/T key-range slice
            ptr = self.slice_ptr.get(idx, 0)
            self.slice_ptr[idx] = (ptr + 1) % self.T
            lo = self.U * ptr // self.T; hi = self.U * (ptr + 1) // self.T
            src = {k: v for k, v in self.levels[idx].items() if lo <= k < hi}
            if not src:  # slice empty (skew): take smallest keys instead
                keys = sorted(self.levels[idx])[:max(1, len(self.levels[idx]) // self.T)]
                src = {k: self.levels[idx][k] for k in keys}
                lo, hi = min(keys), max(keys) + 1
            dst_slice = {k: v for k, v in self.levels[idx + 1].items() if lo <= k < hi}
            merged, cost = merge_dicts([src, dst_slice])
            self.compaction += cost
            for k in src:
                del self.levels[idx][k]
            for k in dst_slice:
                del self.levels[idx + 1][k]
            self.levels[idx + 1].update(merged)
            idx_next = idx + 1
            # cascade check on next level, then re-check current
            self._compact_from(idx_next)
    def stored(self):
        return sum(len(r) for r in self.l0) + sum(len(d) for d in self.levels)
    def read_amp(self):
        return len(self.l0) + sum(1 for d in self.levels if d)
    def newest(self):
        out = {}
        for d in reversed(self.levels):
            out.update(d)
        for r in self.l0:  # oldest first
            out.update(r)
        return out

def run_policy(policy, ops_list, T, F, universe):
    eng = Tiered(T) if policy == "tiered" else Leveled(T, F, universe)
    live = set(); read_samples = []; space_samples = []
    buf = {}
    for i, (k, is_del) in enumerate(ops_list):
        buf[k] = is_del
        if is_del:
            live.discard(k)
        else:
            live.add(k)
        if len(buf) >= F or i == len(ops_list) - 1:
            eng.flush(buf); buf = {}
            read_samples.append(eng.read_amp())
            if live:
                space_samples.append(eng.stored() / len(live))
    wa = (len(ops_list) + eng.compaction) / len(ops_list)
    return {
        "wa": wa, "stored": eng.stored(), "live": len(live),
        "space_end": eng.stored() / max(1, len(live)),
        "space_mean": statistics.mean(space_samples),
        "space_max": max(space_samples),
        "read_mean": statistics.mean(read_samples),
        "read_max": max(read_samples),
        "newest": eng.newest(),
    }

def main():
    ops_n = int(120000 * SCALE) or 12000
    F = 1000
    print(f"ops={ops_n} F={F}")
    for kind in ("insert", "uniform", "zipf", "delete"):
        ops_list, U = gen_ops(kind, ops_n, random.Random(42))
        for T in ((4,) if kind in ("zipf", "delete") else (2, 4, 10)):
            for policy in ("tiered", "leveled"):
                r = run_policy(policy, ops_list, T, F, U)
                print(f"{kind} T={T} {policy}: WA={r['wa']:.3f} "
                      f"space_end={r['space_end']:.3f} space_mean={r['space_mean']:.3f} "
                      f"space_max={r['space_max']:.3f} read_mean={r['read_mean']:.2f} "
                      f"read_max={r['read_max']} live={r['live']} stored={r['stored']}")

if __name__ == "__main__":
    main()
