"""exp463: retry storm / metastable failure. Batch-service queue:
capacity 100/step, fresh 70/step, burst 160/step for 10 steps (excess
~600, wait ~6 steps), client deadline 3 steps. A timed-out client may
retry (max 3 retries) while the original copy stays in queue (zombie
work). Policies: none / immediate / backoff+full-jitter / retry budget
10% of fresh / immediate+cancel-old-copy. Fluid theory: collapsed
state has cap+1=4 copies per id, offered 280>100, useful goodput
100/4=25/step, waste 3/4. Budget caps offered at 77<100 so it drains;
backoff only delays copies, total work unchanged. Robustness: fresh
85 (rho .85), double burst, Poisson noise across seeds.
Metrics: recovery steps after burst end (queue<50 for 5 steps, None
if censored at horizon), queue at +200, useful/step and waste frac
over last 50 steps, copies per fresh over last 50 steps.
"""
import os, random, statistics
from collections import deque, defaultdict

SCALE = float(os.environ.get("SCALE", "1"))

def simulate(policy, fresh=70.0, capacity=100, burst_rate=160.0,
             burst_len=10, burst_start=50, horizon=360, deadline=3,
             max_retries=3, budget_frac=0.10, seed=0):
    rng = random.Random(seed)
    q = deque()                      # (id, attempt, enqueue_t)
    events = defaultdict(list)       # t -> [(id, attempt)]
    satisfied, abandoned, cancelled = set(), set(), set()
    first_arrival = {}
    tokens = 0.0
    next_id = 0
    queue_hist, useful_hist, waste_hist = [], [], []
    copies_hist, fresh_hist = [], []
    burst_end = burst_start + burst_len

    def enqueue(rid, attempt, t):
        q.append((rid, attempt, t))
        if policy == "none":
            return
        wait = 0
        if policy == "backoff":
            wait = int(rng.uniform(0, 3 * (2 ** attempt)))
        events[t + deadline + wait].append((rid, attempt))

    for t in range(horizon):
        rate = burst_rate if burst_start <= t < burst_end else fresh
        n_fresh = max(0, int(round(rng.gauss(rate, rate ** 0.5))))
        copies = 0
        for _ in range(n_fresh):
            first_arrival[next_id] = t
            enqueue(next_id, 0, t); copies += 1; next_id += 1
        tokens = min(tokens + budget_frac * fresh, 2 * fresh)
        for rid, attempt in events.pop(t, []):
            if rid in satisfied or rid in abandoned:
                continue
            if attempt >= max_retries:
                abandoned.add(rid); continue
            if policy == "budget":
                if tokens < 1.0:
                    continue          # denied: still waiting on original
                tokens -= 1.0
            if policy == "cancel":
                cancelled.add((rid, attempt))
            enqueue(rid, attempt + 1, t); copies += 1
        useful = waste = 0
        served = 0
        while q and served < capacity:
            rid, attempt, _ = q.popleft()
            if (rid, attempt) in cancelled:
                continue              # skipped free at dequeue
            served += 1
            if rid in satisfied or rid in abandoned:
                waste += 1
            else:
                satisfied.add(rid); useful += 1
        queue_hist.append(len(q)); useful_hist.append(useful)
        waste_hist.append(waste); copies_hist.append(copies)
        fresh_hist.append(n_fresh)

    recovery = None
    for t in range(burst_end, horizon - 5):
        if all(queue_hist[t + i] < 50 for i in range(5)):
            recovery = t - burst_end; break
    last = slice(horizon - 50, horizon)
    u, w = sum(useful_hist[last]), sum(waste_hist[last])
    return dict(policy=policy, fresh=fresh, recovery=recovery,
                queue200=queue_hist[min(burst_end + 200, horizon - 1)],
                queue_end=queue_hist[-1], max_queue=max(queue_hist),
                useful_per_step=u / 50.0,
                waste_frac=(w / (u + w)) if u + w else 0.0,
                copies_per_fresh=(sum(copies_hist[last]) /
                                  max(1, sum(fresh_hist[last]))),
                queue_slope=(queue_hist[-1] - queue_hist[horizon - 50]) / 50.0)

def run(policy, seeds=8, **kw):
    rs = [simulate(policy, seed=46300 + s, **kw) for s in range(seeds)]
    rec = [r["recovery"] for r in rs]
    agg = dict(policy=policy,
               recovery_med=(statistics.median([r for r in rec if r is not None])
                             if any(r is not None for r in rec) else None),
               n_recovered=sum(r is not None for r in rec), seeds=seeds)
    for k in ("queue200", "useful_per_step", "waste_frac",
              "copies_per_fresh", "queue_slope", "max_queue"):
        vals = [r[k] for r in rs]
        agg[k] = statistics.median(vals)
        agg[k + "_sd"] = statistics.pstdev(vals)
    return agg

def main():
    seeds = max(2, int(8 * SCALE))
    for policy in ("none", "immediate", "backoff", "budget", "cancel"):
        print(run(policy, seeds=seeds), flush=True)
    print("robust fresh85 budget:", run("budget", seeds=seeds, fresh=85.0), flush=True)
    print("robust fresh85 immediate:", run("immediate", seeds=seeds, fresh=85.0), flush=True)
    print("robust burst20 none:", run("none", seeds=seeds, burst_len=20), flush=True)
    print("robust burst20 budget:", run("budget", seeds=seeds, burst_len=20), flush=True)
    print("robust burst20 immediate:", run("immediate", seeds=seeds, burst_len=20), flush=True)

if __name__ == "__main__":
    main()
