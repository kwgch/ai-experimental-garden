"""exp372: B-tree leaf occupancy hysteresis under delete/reinsert (Unc371).

Leaf-only model as exp369: capacity M, split 16+17 (M=32). Deletion:
min occupancy ceil(M/2)=16; on underflow borrow boundary key from a
sibling with >16, else merge with sibling (<=31 keys). Occupancy =
n/(leaves*M); median leaf occupancy also reported (mean vs median check).
Phases: insert 60k random -> delete half random -> reinsert random ->
second cycle; separate ascending-delete branch; M=8 robustness.
Alternative: occupancy is path-independent state function of n only.
"""
import bisect, random, statistics, sys

class Leaves:
    def __init__(self, M):
        self.M = M
        self.min_occ = (M + 1) // 2
        self.leaves = [[]]
        self.firsts = [None]
        self.splits = self.merges = self.borrows = 0

    def _find(self, k):
        if len(self.leaves) == 1:
            return 0
        return bisect.bisect_right(self.firsts, k, lo=1) - 1

    def _sync(self, i):
        self.firsts[i] = self.leaves[i][0] if self.leaves[i] else None

    def insert(self, k):
        i = self._find(k)
        leaf = self.leaves[i]
        bisect.insort(leaf, k)
        self._sync(i)
        if len(leaf) > self.M:
            mid = (self.M + 1) // 2
            left, right = leaf[:mid], leaf[mid:]
            self.leaves[i] = left
            self.leaves.insert(i + 1, right)
            self.firsts[i] = left[0]
            self.firsts.insert(i + 1, right[0])
            self.splits += 1

    def delete(self, k):
        i = self._find(k)
        leaf = self.leaves[i]
        j = bisect.bisect_left(leaf, k)
        assert j < len(leaf) and leaf[j] == k, (k, i)
        leaf.pop(j)
        if len(self.leaves) == 1:
            self._sync(0)
            return
        if len(leaf) >= self.min_occ:
            self._sync(i)
            return
        # underflow: borrow from richer sibling, else merge
        left = i - 1 if i > 0 else None
        right = i + 1 if i + 1 < len(self.leaves) else None
        donor = None
        for cand in (left, right):
            if cand is not None and len(self.leaves[cand]) > self.min_occ:
                if donor is None or len(self.leaves[cand]) > len(self.leaves[donor]):
                    donor = cand
        if donor is not None:
            if donor < i:
                leaf.insert(0, self.leaves[donor].pop())
            else:
                leaf.append(self.leaves[donor].pop(0))
                self._sync(donor)
            self._sync(i)
            self.borrows += 1
            return
        # merge with a sibling (prefer left)
        if left is not None:
            self.leaves[left].extend(leaf)
            del self.leaves[i]; del self.firsts[i]
            self._sync(left)
        else:
            leaf.extend(self.leaves[right])
            del self.leaves[right]; del self.firsts[right]
            self._sync(i)
        self.merges += 1

    def stats(self):
        n = sum(len(l) for l in self.leaves)
        occs = [len(l) / self.M for l in self.leaves]
        return dict(n=n, leaves=len(self.leaves),
                    occ=n / (len(self.leaves) * self.M),
                    median=statistics.median(occs),
                    min_occ=min(occs), max_occ=max(occs),
                    splits=self.splits, merges=self.merges, borrows=self.borrows,
                    keys=sorted(k for l in self.leaves for k in l))

def run_cycle(M, n, seed):
    rng = random.Random(seed)
    keys = list(range(n))
    order = keys[:]; rng.shuffle(order)
    t = Leaves(M)
    for k in order:
        t.insert(k)
    out = {"insert": t.stats()}
    deleted = order[: n // 2]  # random half (insertion order prefix)
    m0, b0 = t.merges, t.borrows
    for k in deleted:
        t.delete(k)
    out["del_rand"] = t.stats()
    out["del_rand"]["merges_phase"] = t.merges - m0
    out["del_rand"]["borrows_phase"] = t.borrows - b0
    re = deleted[:]; rng.shuffle(re)
    for k in re:
        t.insert(k)
    out["reinsert"] = t.stats()
    # second cycle
    deleted2 = re[: n // 2]
    for k in deleted2:
        t.delete(k)
    out["del2"] = t.stats()
    re2 = deleted2[:]; rng.shuffle(re2)
    for k in re2:
        t.insert(k)
    out["reinsert2"] = t.stats()
    # ascending delete branch from fresh random insert (same seed order)
    t2 = Leaves(M)
    for k in order:
        t2.insert(k)
    for k in range(n // 2):
        t2.delete(k)
    out["del_asc"] = t2.stats()
    # ascending reinsert after ascending delete
    for k in range(n // 2):
        t2.insert(k)
    out["reinsert_asc"] = t2.stats()
    return out

def main(scale=1.0):
    n = 60000 if scale >= 1 else 6000
    reps = 6 if scale >= 1 else 3
    print(f"n={n} reps={reps} M=32 min16", flush=True)
    agg = {}
    for r in range(reps):
        out = run_cycle(32, n, 372000 + r)
        for phase, st in out.items():
            agg.setdefault(phase, []).append(st)
    for phase, sts in agg.items():
        occs = [s["occ"] for s in sts]
        extra = ""
        if "merges_phase" in sts[0]:
            extra = (f" merges={statistics.mean([s['merges_phase'] for s in sts]):.1f}"
                     f" borrows={statistics.mean([s['borrows_phase'] for s in sts]):.1f}")
        print(f"{phase}: occ mean={statistics.mean(occs):.4f} sd={statistics.pstdev(occs):.4f} "
              f"median_leaf={statistics.mean([s['median'] for s in sts]):.4f} "
              f"leaves={statistics.mean([s['leaves'] for s in sts]):.1f} "
              f"min_occ={min(s['min_occ'] for s in sts):.3f}{extra}", flush=True)
    gaps = [abs(a["occ"] - b["occ"]) for a, b in zip(agg["insert"], agg["reinsert"])]
    gaps2 = [abs(a["occ"] - b["occ"]) for a, b in zip(agg["reinsert"], agg["reinsert2"])]
    print(f"hysteresis_gap insert-vs-reinsert mean={statistics.mean(gaps):.4f} "
          f"cycle2_gap mean={statistics.mean(gaps2):.4f}", flush=True)
    # robustness M=8
    agg8 = {}
    for r in range(reps):
        out = run_cycle(8, n, 372500 + r)
        for phase, st in out.items():
            agg8.setdefault(phase, []).append(st)
    for phase in ("insert", "del_rand", "reinsert", "del_asc"):
        occs = [s["occ"] for s in agg8[phase]]
        print(f"M8 {phase}: occ mean={statistics.mean(occs):.4f} sd={statistics.pstdev(occs):.4f}", flush=True)
    gaps8 = [abs(a["occ"] - b["occ"]) for a, b in zip(agg8["insert"], agg8["reinsert"])]
    print(f"M8 hysteresis_gap mean={statistics.mean(gaps8):.4f}", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
