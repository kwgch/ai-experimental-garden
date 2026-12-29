#!/usr/bin/env python3
"""exp472: cache stampede under backend capacity C and own-result waiting.

Epoch starts at t=0 with first arrival. Arrivals Poisson(lam). Each arrival
that arrives before the first recomputation completes joins the epoch and
(enqueues) its own recomputation; backend runs C in parallel FIFO.
Metrics: arrivals before first completion, started before first completion,
queued ghost at first completion, own-result latency (uncancelled, all
queued jobs eventually run), shared latency (first completion - arrival).
"""
import heapq
import math
import random
import statistics


def sample_d(kind, rng):
    if kind == "det":
        return 1.0
    if kind == "exp":
        return rng.expovariate(1.0)
    if kind == "ln2":
        return math.exp(rng.gauss(-2.0, 2.0))  # mean 1, median e^-2
    raise ValueError(kind)


def simulate(kind, capacity, lam=100.0, rng=None):
    rng = rng or random.Random(0)
    # generate arrivals until first completion is known: first job starts at 0.
    # We simulate event by event; arrivals generated lazily.
    arrivals = [0.0]
    next_arrival = rng.expovariate(lam)
    # job state: (arrival, duration, start, finish)
    durations = [sample_d(kind, rng)]
    starts = [None]
    finishes = [None]
    running = []  # heap of (finish, job_id)
    queue = []    # job ids waiting, FIFO
    first_completion = None
    started_before_first = 0
    arrivals_before_first = 0

    def start_job(jid, t):
        starts[jid] = t
        finishes[jid] = t + durations[jid]
        heapq.heappush(running, (finishes[jid], jid))

    start_job(0, 0.0)
    started_before_first = 1
    arrivals_before_first = 1
    t = 0.0
    # Phase 1: until first completion; arrivals join epoch.
    while True:
        next_finish = running[0][0]
        if next_arrival < next_finish:
            t = next_arrival
            jid = len(arrivals)
            arrivals.append(t)
            durations.append(sample_d(kind, rng))
            starts.append(None)
            finishes.append(None)
            arrivals_before_first += 1
            if len(running) < capacity:
                start_job(jid, t)
                started_before_first += 1
            else:
                queue.append(jid)
            next_arrival = t + rng.expovariate(lam)
        else:
            first_completion = next_finish
            break
    ghost_queued = len(queue)
    # Phase 2: drain queue uncancelled for own-result latency of epoch jobs.
    while queue or running:
        ft, jid = heapq.heappop(running)
        if queue:
            start_job(queue.pop(0), ft)
    own_latency = [finishes[i] - arrivals[i] for i in range(len(arrivals))]
    shared_latency = [first_completion - a for a in arrivals]
    return {
        "first_completion": first_completion,
        "arrivals_before_first": arrivals_before_first,
        "started_before_first": started_before_first,
        "ghost_queued": ghost_queued,
        "own_mean": statistics.mean(own_latency),
        "own_median": statistics.median(own_latency),
        "shared_median": statistics.median(shared_latency),
        "shared_mean": statistics.mean(shared_latency),
    }


def unlimited_own(kind, lam=100.0, rng=None):
    """No capacity limit: each arrival starts own job; epoch ends at first finish."""
    rng = rng or random.Random(0)
    arrivals = [0.0]
    durations = [sample_d(kind, rng)]
    first_completion = durations[0]
    t = 0.0
    while True:
        t += rng.expovariate(lam)
        d = sample_d(kind, rng)
        if t >= first_completion:
            break
        arrivals.append(t)
        durations.append(d)
        first_completion = min(first_completion, t + d)
    own = durations[:]  # latency = own duration
    shared = [first_completion - a for a in arrivals]
    return {
        "first_completion": first_completion,
        "arrivals": len(arrivals),
        "own_mean": statistics.mean(own),
        "own_median": statistics.median(own),
        "shared_median": statistics.median(shared),
    }


def agg(rows, key):
    vals = [r[key] for r in rows]
    return statistics.mean(vals)


def main():
    for kind in ["det", "exp", "ln2"]:
        for cap in [4, 16]:
            rows = [simulate(kind, cap, rng=random.Random(1000 + s)) for s in range(300)]
            print(f"{kind} C={cap} first={agg(rows,'first_completion'):.4f} "
                  f"arrivals={agg(rows,'arrivals_before_first'):.2f} "
                  f"started={agg(rows,'started_before_first'):.2f} "
                  f"ghost={agg(rows,'ghost_queued'):.2f} "
                  f"own_mean={agg(rows,'own_mean'):.3f} own_med={agg(rows,'own_median'):.3f} "
                  f"shared_med={agg(rows,'shared_median'):.4f}")
    for kind in ["det", "exp", "ln2"]:
        rows = [unlimited_own(kind, rng=random.Random(2000 + s)) for s in range(300)]
        # pooled medians approximated by mean of per-epoch medians
        print(f"{kind} unlimited first={agg(rows,'first_completion'):.4f} "
              f"arrivals={agg(rows,'arrivals'):.2f} own_mean={agg(rows,'own_mean'):.3f} "
              f"own_med={agg(rows,'own_median'):.3f} shared_med={agg(rows,'shared_median'):.4f}")
    # robustness lam=10
    for kind in ["det", "ln2"]:
        rows = [simulate(kind, 4, lam=10.0, rng=random.Random(3000 + s)) for s in range(300)]
        print(f"robust {kind} lam10 C=4 first={agg(rows,'first_completion'):.4f} "
              f"arrivals={agg(rows,'arrivals_before_first'):.2f} ghost={agg(rows,'ghost_queued'):.2f} "
              f"own_mean={agg(rows,'own_mean'):.3f}")


if __name__ == "__main__":
    main()
