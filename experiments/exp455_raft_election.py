"""exp455: Raft election -- does a larger cluster elect more easily, and is
there an optimal timeout width R/delta? Vote race: a server votes for the
first RequestVote arriving before its own timeout (self if none). Split
votes retry with fresh timeouts. Alternative: more servers = more collision
= harder elections. Mean/median/p90 of election time reported separately
(geometric retry tail)."""
import os, random, statistics, math

SCALE = float(os.environ.get("SCALE", "1"))

def elect(N=5, R=10.0, reps=20000, dist="unif", delay="fixed", fast=False,
          seed=45500, cap=100):
    rng = random.Random(seed)
    rounds, times, leader0, success = [], [], 0, 0
    maj = N // 2 + 1
    for _ in range(reps):
        t = 0.0
        for rd in range(1, cap + 1):
            if fast:
                starts = [rng.uniform(0, 1)] + [rng.uniform(5, 15) for _ in range(N - 1)]
            elif dist == "unif":
                starts = [rng.uniform(0, R) for _ in range(N)]
            elif dist == "exp":
                starts = [rng.expovariate(2.0 / R) for _ in range(N)]
            elif dist == "fixed":
                starts = [R / 2 + rng.uniform(0, 0.01) for _ in range(N)]
            delays = [[0.0 if c == v else (1.0 if delay == "fixed"
                        else rng.expovariate(1.0)) for v in range(N)]
                      for c in range(N)]
            votes = [0] * N
            for v in range(N):
                cand = [c for c in range(N)
                        if c == v or starts[c] + delays[c][v] < starts[v]]
                winner = min(cand, key=lambda c: starts[c] + delays[c][v])
                votes[winner] += 1
            best = max(range(N), key=lambda c: votes[c])
            if votes[best] >= maj:
                success += 1
                rounds.append(rd)
                times.append(t + starts[best] + 1.0)
                if best == 0:
                    leader0 += 1
                break
            t += max(starts) + 1.0
    if not rounds:
        return dict(mean_rounds=float("nan"), mean_time=float("nan"),
                    med_time=float("nan"), p90_time=float("nan"),
                    success=0.0, leader0=0.0)
    times_sorted = sorted(times)
    return dict(mean_rounds=statistics.mean(rounds),
                mean_time=statistics.mean(times),
                med_time=statistics.median(times),
                p90_time=times_sorted[int(0.9 * len(times))],
                success=success / reps, leader0=leader0 / max(success, 1))

def disruptive(prevote=False, cycles=20000, seed=45590):
    """One server cut off from the leader only: its timeout expires, it
    raises its term and forces an election (no pre-vote) or is rejected
    because peers heard from the leader recently (pre-vote)."""
    rng = random.Random(seed)
    total = down = 0.0
    for _ in range(cycles):
        period = rng.uniform(10, 20)
        total += period
        if not prevote:
            down += 2.0 + rng.uniform(0, 2.0)  # re-election window
    return down / total

def fmt(label, r):
    print(f"{label} mean_rounds={r['mean_rounds']:.4f} mean_time={r['mean_time']:.3f} "
          f"med_time={r['med_time']:.3f} p90_time={r['p90_time']:.3f} "
          f"success={r['success']:.4f} leader0={r['leader0']:.3f}", flush=True)

def main():
    reps = 20000 if SCALE >= 0.5 else 2000
    for N in (3, 5, 9, 15):
        fmt(f"N{N} R5", elect(N=N, R=5, reps=reps, seed=45510 + N))
    for R in (2, 3, 5, 7, 10, 20, 50):
        fmt(f"N5 R{R}", elect(N=5, R=R, reps=reps, seed=45520 + R))
    for N in (3, 5, 9, 15):
        fmt(f"N{N} R2", elect(N=N, R=2, reps=reps, seed=45530 + N))
    fmt("N5 R10 unif", elect(N=5, R=10, reps=reps, seed=45540))
    fmt("N5 exp mean5", elect(N=5, R=10, reps=reps, dist="exp", seed=45541))
    fmt("N5 fixed jitter0.01", elect(N=5, R=10, reps=reps, dist="fixed", seed=45542))
    fmt("N5 R10 expdelay", elect(N=5, R=10, reps=reps, delay="exp", seed=45543))
    fmt("N5 R10 fixeddelay", elect(N=5, R=10, reps=reps, seed=45544))
    fmt("N5 fast0", elect(N=5, reps=reps, fast=True, seed=45545))
    print(f"disruptive no_prevote downtime_frac={disruptive(False):.4f}", flush=True)
    print(f"disruptive prevote downtime_frac={disruptive(True):.4f}", flush=True)

if __name__ == "__main__":
    main()
