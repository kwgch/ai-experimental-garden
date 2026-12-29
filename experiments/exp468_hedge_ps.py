"""exp468 follow-up (Uncertainty466): hedged requests under contention.

exp465: independent copies, Pareto alpha=1.5, hedge at median ->
p99 ratio 3.90, work ratio 0.82. exp466: cancel delay / load
feedback boundaries. Open: (a) processor-sharing single server where
copies compete for the same capacity, (b) common slowdown factor F
multiplying both copies (vs identical-copy mixture, work ratio 1.56
at rho_mix=0.5 in exp465).

Smoke centers (n=12000 jobs, 1 seed):
- PS rho=0.5: mean 2.05->1.69, p99 14.0->7.8 (1.79x)
- PS rho=0.8: mean 4.54->4.88 (worse), p99 34.3->27.8 (1.24x)
- PS cancel delay 0.5 service units: rho=0.5 mean 3.38 (worse than
  no hedge), rho=0.8 blow-up (ghost work pushes effective rho>1)
- Common factor lognormal sigma: work ratio 0.83 (sigma0) ->
  0.86/0.90/0.93 (sigma 0.5/1/1.5), finish-time gain persists ~1.6x.
  Common factor barely dents hedging, unlike identical copies.
PS mean check: M/G/1 PS E[T]=E[S]/(1-rho)=2.0 at rho=0.5, 5.0 at 0.8.
Efficient PS via virtual time: v advances at rate 1/k while busy;
copy deadline in virtual time = v_start + service. Heap of deadlines,
lazy deletion; sibling cancel decrements k immediately, ghost copies
(cancel delay) stay as deadline entries with kind=2.
"""
import random, math, statistics, heapq

ALPHA = 1.5
XM = (ALPHA - 1) / ALPHA          # mean service = 1
D = XM * 2 ** (1 / ALPHA)         # median service = 0.529

def pareto(rng):
    return XM * (1 - rng.random()) ** (-1 / ALPHA)

def sim_ps(rho, hedge=False, cancel_delay=0.0, n=16000, seed=1):
    rng = random.Random(seed)
    t = 0.0; v = 0.0; k = 0            # real time, virtual service, active copies
    heap = []                          # (virtual deadline, seq, job, kind, gen)
    seq = 0
    jobs = {}                          # job -> [arrival, gen, active_copies]
    hedge_events = []                  # (time, job)
    next_arr = rng.expovariate(rho)
    arrived = 0; resp = []
    total_arrivals = n + 3000
    while len(resp) < n:
        # clean heap top of stale entries
        while heap:
            dl, _, jid, kind, gen = heap[0]
            if kind == 2 or (jid in jobs and jobs[jid][1] == gen):
                break
            heapq.heappop(heap)
        t_complete = t + (heap[0][0] - v) * k if heap and k else 1e18
        t_hedge = hedge_events[0][0] if hedge_events else 1e18
        t_arr = next_arr if arrived < total_arrivals else 1e18
        t_next = min(t_complete, t_hedge, t_arr)
        if k and t_next > t:
            v += (t_next - t) / k
        t = t_next
        if t_next == t_complete and heap:
            dl, _, jid, kind, gen = heapq.heappop(heap)
            k -= 1
            if kind < 2 and jid in jobs and jobs[jid][1] == gen:
                resp.append(t - jobs[jid][0])
                siblings = jobs[jid][2] - 1
                del jobs[jid]
                if siblings > 0:
                    if cancel_delay > 0:
                        for _ in range(siblings):
                            seq += 1
                            heapq.heappush(heap, (v + cancel_delay, seq, jid, 2, gen))
                        # ghost copies replace siblings in k: net k unchanged
                        # (winner already decremented; siblings stay counted)
                    else:
                        k -= siblings
            continue
        if hedge_events and t_next == t_hedge:
            while hedge_events and hedge_events[0][0] <= t + 1e-12:
                _, jid = heapq.heappop(hedge_events)
                if jid in jobs:
                    jobs[jid][2] += 1; k += 1; seq += 1
                    heapq.heappush(heap, (v + pareto(rng), seq, jid, 1, jobs[jid][1]))
            continue
        # arrival
        jid = arrived; arrived += 1
        jobs[jid] = [t, jid, 1]; k += 1; seq += 1
        heapq.heappush(heap, (v + pareto(rng), seq, jid, 0, jid))
        if hedge:
            heapq.heappush(hedge_events, (t + D, jid))
        next_arr = t + rng.expovariate(rho)
    resp = resp[:n]
    s = sorted(resp)
    return {"mean": statistics.mean(resp), "p99": s[int(0.99 * n)],
            "median": s[n // 2]}

def common_factor(sigma, reps=300000, seed=3):
    rng = random.Random(seed)
    tot = base = fin = finb = 0.0
    for _ in range(reps):
        F = math.exp(rng.gauss(-sigma * sigma / 2, sigma))
        s1 = pareto(rng) * F; s2 = pareto(rng) * F
        base += s1; finb += s1
        if s1 <= D:
            tot += s1; fin += s1
        else:
            f = min(s1, D + s2); fin += f; tot += D + 2 * (f - D)
    return {"work_ratio": tot / base, "finish_gain": finb / fin}

def main():
    print(f"median service d={D:.3f}")
    for rho in [0.5, 0.8]:
        for hedge, cd in [(False, 0.0), (True, 0.0), (True, 0.1), (True, 0.5)]:
            rows = [sim_ps(rho, hedge, cd, seed=s) for s in (1, 2, 3)]
            med = {key: round(statistics.median(r[key] for r in rows), 3)
                   for key in rows[0]}
            print(f"PS rho={rho} hedge={hedge} cancel_delay={cd} {med} "
                  f"mean_range=[{min(r['mean'] for r in rows):.2f},"
                  f"{max(r['mean'] for r in rows):.2f}]")
    for sigma in [0.0, 0.5, 1.0, 1.5, 2.0]:
        r = common_factor(sigma)
        print(f"common sigma={sigma} work_ratio={r['work_ratio']:.3f} "
              f"finish_gain={r['finish_gain']:.3f}")

if __name__ == "__main__":
    main()
