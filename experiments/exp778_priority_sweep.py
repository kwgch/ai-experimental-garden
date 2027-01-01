"""exp778: priority queue sweeps - share, 3 classes, preemptive, aging, service tail."""
import math, random, statistics, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp777_priority_queue import cobham, simulate, summarize, service

def simulate_preemptive(lams, n=200000, seed=1):
    """Two-class preemptive-resume, exponential service. Returns responses per class."""
    rng = random.Random(seed)
    total = sum(lams); jobs = []; t = 0.0
    for i in range(n):
        t += rng.expovariate(total)
        cls = 0 if rng.random() * total < lams[0] else 1
        jobs.append([t, cls, rng.expovariate(1.0)])  # arrival, cls, remaining
    from collections import deque
    queues = [deque(), deque()]; resp = [[], []]
    idx, now, warm, done = 0, 0.0, n // 10, 0
    current = None  # job index in service
    while done < n:
        while idx < n and jobs[idx][0] <= now:
            queues[jobs[idx][1]].append(idx); idx += 1
        if current is None:
            if queues[0] or queues[1]:
                cls = 0 if queues[0] else 1
                current = queues[cls].popleft()
            elif idx < n:
                now = jobs[idx][0]; continue
            else:
                break
        # run until completion or next arrival (only high arrival preempts low)
        finish = now + jobs[current][2]
        next_arr = jobs[idx][0] if idx < n else math.inf
        if finish <= next_arr:
            now = finish
            if current >= warm:
                resp[jobs[current][1]].append(now - jobs[current][0])
            current = None; done += 1
        else:
            jobs[current][2] -= (next_arr - now); now = next_arr
            # enqueue arrivals at now, then preempt if high waiting and current is low
            while idx < n and jobs[idx][0] <= now:
                queues[jobs[idx][1]].append(idx); idx += 1
            if jobs[current][1] == 1 and queues[0]:
                queues[1].appendleft(current); current = None
    return resp

def report(label, lams, **kw):
    res = summarize(lams, n=kw.pop("n", 150000), reps=kw.pop("reps", 5), **kw)
    parts = " | ".join(f"c{c} mean={m:.3f} se={se:.3f} med={med:.3f}"
                       for c, (m, se, med, w) in enumerate(res))
    ratio = res[-1][0] / res[0][0] if len(res) > 1 else float("nan")
    print(f"{label}: {parts} ratio_last/first={ratio:.3f}")
    return res

if __name__ == "__main__":
    for lh in (0.1, 0.3, 0.7, 0.85):
        print(f"cobham lh={lh}:", [round(x, 3) for x in cobham([lh, 0.9 - lh], [2, 2])])
        report(f"lh={lh}", [lh, 0.9 - lh], seed0=int(lh * 1000))
    print("cobham 3class:", [round(x, 3) for x in cobham([0.3, 0.3, 0.3], [2, 2, 2])])
    report("3class", [0.3, 0.3, 0.3], seed0=500)
    # preemptive
    pooled = [[], []]; means = [[], []]
    for r in range(5):
        resp = simulate_preemptive([0.5, 0.4], seed=600 + r)
        for c in range(2):
            pooled[c].extend(resp[c]); means[c].append(statistics.fmean(resp[c]))
    for c in range(2):
        print(f"preemptive class{c}: response mean={statistics.fmean(means[c]):.3f} "
              f"se={statistics.pstdev(means[c])/math.sqrt(5):.3f} median={statistics.median(pooled[c]):.3f}")
    report("rho0.95 lh0.5", [0.5, 0.45], seed0=700)
    report("lognorm1", [0.5, 0.4], kind="lognorm1", seed0=800)
    report("aging10", [0.5, 0.4], aging=10.0, seed0=900)
    report("rho0.5", [0.25, 0.25], seed0=1000)
