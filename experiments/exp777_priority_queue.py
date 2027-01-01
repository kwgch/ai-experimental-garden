"""exp777: two-class nonpreemptive priority M/G/1 vs FCFS (Cobham)."""
import math, random, statistics
from collections import deque

def cobham(lams, es2):
    w0 = sum(l * e / 2 for l, e in zip(lams, es2))
    out, s = [], 0.0
    for l in lams:
        prev = s; s += l
        out.append(w0 / ((1 - prev) * (1 - s)))
    return out

def service(kind, rng):
    if kind == "exp": return rng.expovariate(1.0)
    if kind == "det": return 1.0
    if kind == "lognorm1": return rng.lognormvariate(-0.5, 1.0)  # mean 1
    raise ValueError(kind)

def simulate(lams, kind="exp", n=300000, seed=1, mode="priority", aging=None):
    """Return waits per class (warmup first 10% of arrivals excluded)."""
    rng = random.Random(seed)
    total = sum(lams)
    jobs = []  # (arrival, cls, service)
    t = 0.0
    for i in range(n):
        t += rng.expovariate(total)
        u, acc, cls = rng.random() * total, 0.0, len(lams) - 1
        for c, l in enumerate(lams):
            acc += l
            if u < acc: cls = c; break
        jobs.append((t, cls, service(kind, rng)))
    queues = [deque() for _ in lams]
    waits = [[] for _ in lams]
    idx, now, warm = 0, 0.0, n // 10
    done = 0
    while done < n:
        while idx < n and jobs[idx][0] <= now:
            queues[jobs[idx][1]].append(idx); idx += 1
        if not any(queues):
            now = max(now, jobs[idx][0]); continue
        if mode == "fcfs":
            cand = [(queues[c][0], c) for c in range(len(lams)) if queues[c]]
            j, cls = min(cand, key=lambda x: jobs[x[0]][0])
            queues[cls].popleft()
        elif aging is not None and len(lams) == 2 and queues[1] and now - jobs[queues[1][0]][0] >= aging:
            # promoted low head competes with high head by effective time
            low_eff = jobs[queues[1][0]][0] + aging
            if queues[0] and jobs[queues[0][0]][0] < low_eff:
                cls = 0
            else:
                cls = 1
            j = queues[cls].popleft()
        else:
            cls = next(c for c in range(len(lams)) if queues[c])
            j = queues[cls].popleft()
        arr, _, svc = jobs[j]
        if j >= warm:
            waits[cls].append(now - arr)
        now += svc; done += 1
    return waits

def summarize(lams, kind="exp", n=300000, reps=8, mode="priority", aging=None, seed0=100):
    pooled = [[] for _ in lams]; rep_means = [[] for _ in lams]
    for r in range(reps):
        w = simulate(lams, kind, n, seed0 + r, mode, aging)
        for c in range(len(lams)):
            pooled[c].extend(w[c]); rep_means[c].append(statistics.fmean(w[c]))
    out = []
    for c in range(len(lams)):
        m = statistics.fmean(rep_means[c])
        se = (statistics.pstdev(rep_means[c]) / math.sqrt(reps)) if reps > 1 else 0.0
        out.append((m, se, statistics.median(pooled[c]), pooled[c]))
    return out

if __name__ == "__main__":
    print("cobham exp [0.5,0.4]:", [round(x, 3) for x in cobham([0.5, 0.4], [2, 2])])
    res = summarize([0.5, 0.4])
    for c, (m, se, med, w) in enumerate(res):
        print(f"priority class{c}: mean={m:.3f} se={se:.3f} median={med:.3f} "
              f"p_wait_gt50={sum(1 for x in w if x > 50)/len(w):.4f} n={len(w)}")
    print(f"ratio low/high mean={res[1][0]/res[0][0]:.3f}")
    fcfs = summarize([0.5, 0.4], mode="fcfs", seed0=200)
    allw = fcfs[0][3] + fcfs[1][3]
    print(f"fcfs pooled mean={statistics.fmean(allw):.3f} median={statistics.median(allw):.3f} "
          f"class means={fcfs[0][0]:.3f}/{fcfs[1][0]:.3f}")
    det = summarize([0.5, 0.4], kind="det", seed0=300)
    print(f"det priority: high mean={det[0][0]:.3f} se={det[0][1]:.3f} median={det[0][2]:.3f} | "
          f"low mean={det[1][0]:.3f} se={det[1][1]:.3f} median={det[1][2]:.3f} ratio={det[1][0]/det[0][0]:.3f}")
