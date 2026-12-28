"""exp409: cuckoo hashing failure load vs graph threshold, bucket/choice variants,
greedy kicks, and correlated-choice robustness. BFS augmenting path = exact feasibility."""
import os, random, statistics
from collections import deque

SCALE = float(os.environ.get("SCALE", "1"))

def trial_exact(m, choices, bucket, rng, corr_w=0):
    """Insert until infeasible. Returns (fail_alpha, {mark: cum_disp_per_insert})."""
    occ = [[] for _ in range(m)]
    item_bs = []
    disp_total = 0
    disp_at = {}
    marks = (0.3, 0.4, 0.45, 0.7, 0.8, 0.9)
    cap = m * bucket
    while len(item_bs) < cap:
        if corr_w:
            h1 = rng.randrange(m)
            bs = [h1, (h1 + rng.randint(1, corr_w)) % m]
        else:
            bs = rng.sample(range(m), choices)
        parent = {}
        q = deque()
        for b in bs:
            if b not in parent:
                parent[b] = None
                q.append(b)
        found = None
        while q:
            b = q.popleft()
            if len(occ[b]) < bucket:
                found = b
                break
            for it in occ[b]:
                for nb in item_bs[it]:
                    if nb not in parent:
                        parent[nb] = (b, it)
                        q.append(nb)
        if found is None:
            return len(item_bs) / cap, disp_at
        moves = 0
        b = found
        while parent[b] is not None:
            pb, it = parent[b]
            occ[pb].remove(it)
            occ[b].append(it)
            moves += 1
            b = pb
        occ[b].append(len(item_bs))
        item_bs.append(bs)
        disp_total += moves
        alpha = len(item_bs) / cap
        for mark in marks:
            if mark not in disp_at and alpha >= mark:
                disp_at[mark] = disp_total / len(item_bs)
    return 1.0, disp_at

def trial_greedy(m, rng, maxkicks=500):
    occ = [-1] * m
    item_bs = []
    n = 0
    while n < m:
        bs = rng.sample(range(m), 2)
        cur = len(item_bs)
        item_bs.append(bs)
        b = rng.choice(bs)
        kicks = 0
        while True:
            if occ[b] == -1:
                occ[b] = cur
                break
            occ[b], cur = cur, occ[b]
            kicks += 1
            if kicks > maxkicks:
                return n / m
            b = item_bs[cur][0] if item_bs[cur][1] == b else item_bs[cur][1]
        n += 1
    return 1.0

def summ(label, vals):
    print(f"{label}: n={len(vals)} mean={statistics.mean(vals):.4f} "
          f"median={statistics.median(vals):.4f} sd={statistics.pstdev(vals):.4f} "
          f"min={min(vals):.4f} max={max(vals):.4f}", flush=True)

def main():
    reps = max(4, int(24 * SCALE))
    for m in (512, 2048, 8192):
        fails, d30, d45 = [], [], []
        for s in range(reps):
            a, d = trial_exact(m, 2, 1, random.Random(11000 + s))
            fails.append(a)
            if 0.3 in d: d30.append(d[0.3])
            if 0.45 in d: d45.append(d[0.45])
        summ(f"exact2choice m={m} fail_alpha", fails)
        if d30: summ(f"exact2choice m={m} disp@0.3", d30)
        if d45: summ(f"exact2choice m={m} disp@0.45", d45)
    # 3 choices
    fails, d90 = [], []
    for s in range(max(4, int(16 * SCALE))):
        a, d = trial_exact(8192, 3, 1, random.Random(12000 + s))
        fails.append(a)
        if 0.9 in d: d90.append(d[0.9])
    summ("exact3choice m=8192 fail_alpha", fails)
    if d90: summ("exact3choice disp@0.9", d90)
    # buckets
    for bucket in (2, 4):
        fails, d90 = [], []
        for s in range(max(4, int(16 * SCALE))):
            a, d = trial_exact(2048, 2, bucket, random.Random(13000 + s))
            fails.append(a)
            if 0.9 in d: d90.append(d[0.9])
        summ(f"exact2choice bucket={bucket} m=2048 fail_alpha", fails)
        if d90: summ(f"bucket={bucket} disp@0.9", d90)
    # greedy
    fails = [trial_greedy(2048, random.Random(14000 + s)) for s in range(reps)]
    summ("greedy500 m=2048 fail_alpha", fails)
    # correlated choices robustness
    for w in (16, 256):
        fails = []
        for s in range(reps):
            a, _ = trial_exact(2048, 2, 1, random.Random(15000 + s), corr_w=w)
            fails.append(a)
        summ(f"corrW{w} m=2048 fail_alpha", fails)

if __name__ == "__main__":
    main()
