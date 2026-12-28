"""exp382: async gossip follow-up (Uncertainty381).

Continuous-time: each relevant node has Exp(1) clock. Push: infected
initiate; pull: susceptible initiate; push-pull: both. Infection
rate for count I is I(n-I)/n (push), same (pull), double (push-pull),
so pull/push should coincide unlike synchronous rounds (exp379).
Simulated event-by-event with exact rates (Gillespie on count +
identity for skew/churn variants). Alternative mechanism: sync
rounds from exp379 (push r100=19.67, pull 15.03, push-pull 9.92).
Robustness: skewed targets int(n*u^8), churn (infected reset at
rate c per node, equilibrium 1-c/2 under push-pull).
Headline noise: mean/median/sd/SE over reps; t50/t100 separated.
Adversarial note: Exp clocks memoryless; real gossip has timers,
batching and degree structure that can restore sync-like effects.
"""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))


def run_count(n, mode, rng, fanout=1):
    """Exact count process; returns t50, t100, messages."""
    I, t, msg = 1, 0.0, 0
    t50 = None
    while I < n:
        if mode == "push":
            rate_msg = I * fanout
            p_inf = (n - I) / n
        elif mode == "pull":
            rate_msg = n - I
            p_inf = I / n
        else:  # pushpull
            rate_msg = n
            p_inf = 2 * I * (n - I) / (n * n)
        dt = rng.expovariate(rate_msg)
        t += dt
        msg += 1
        if rng.random() < p_inf:
            I += 1
            if t50 is None and I >= n / 2:
                t50 = t
    return t50, t, msg


def run_skew(n, rng):
    """Async push with target=int(n*u^8); identity matters."""
    infected = bytearray(n)
    infected[0] = 1
    I, t = 1, 0.0
    t50 = None
    while I < n:
        t += rng.expovariate(I)
        target = int(n * rng.random() ** 8)
        if not infected[target]:
            infected[target] = 1
            I += 1
            if t50 is None and I >= n / 2:
                t50 = t
    return t50, t


def run_churn(n, c, rng, t_end=40.0):
    """Push-pull count with per-infected reset rate c; mean frac t in [25,40]."""
    I, t = 1, 0.0
    area, last = 0.0, 25.0
    while t < t_end:
        r_inf = 2 * I * (n - I) / n
        r_reset = c * I
        dt = rng.expovariate(r_inf + r_reset)
        t_next = min(t + dt, t_end)
        if t_next > 25.0:
            area += I / n * (t_next - max(t, 25.0))
        t = t_next
        if t >= t_end:
            break
        if rng.random() < r_inf / (r_inf + r_reset):
            I = min(n, I + 1)
        else:
            I = max(1, I - 1)
    return area / 15.0


def summarize(label, rows, n=None):
    t50 = [r[0] for r in rows if r[0] is not None]
    t100 = [r[1] for r in rows]
    sd = statistics.pstdev(t100)
    extra = ""
    if n and len(rows[0]) > 2:
        extra = f" msg/n mean={statistics.mean([r[2]/n for r in rows]):.3f}"
    print(f"{label}: t50={statistics.mean(t50):.2f} t100 mean={statistics.mean(t100):.3f} "
          f"median={statistics.median(t100):.2f} sd={sd:.3f} SE={sd/math.sqrt(len(rows)):.3f}{extra}")
    return statistics.mean(t100)


def main():
    n = 2000
    reps = max(20, int(400 * SCALE))
    print(f"n={n} reps={reps} ln n={math.log(n):.3f} 2lnn+gamma={2*math.log(n)+0.5772:.3f}")
    res = {}
    for label, mode, kw in [("async push", "push", {}), ("async pull", "pull", {}),
                            ("async pushpull", "pushpull", {}),
                            ("async push fanout2", "push", {"fanout": 2})]:
        rows = [run_count(n, mode, random.Random(7000 * s + len(label)), **kw)
                for s in range(reps)]
        res[label] = (summarize(label, rows, n),
                      statistics.mean([r[2] / n for r in rows]))
    rows = [run_skew(n, random.Random(9000 * s + 3)) for s in range(max(20, reps // 2))]
    res["skew"] = (summarize("async push skew8", rows), None)
    for c in (0.01, 0.1):
        fr = [run_churn(n, c, random.Random(11000 * s + int(c * 1000)))
              for s in range(max(20, reps // 4))]
        print(f"churn c={c}: steady frac mean={statistics.mean(fr):.4f} "
              f"median={statistics.median(fr):.4f} sd={statistics.pstdev(fr):.4f} "
              f"equilibrium={1-c/2:.3f}")
    print(f"ratios: pull/push t100={res['async pull'][0]/res['async push'][0]:.3f} "
          f"pushpull/push={res['async pushpull'][0]/res['async push'][0]:.3f} "
          f"fanout2 t100={res['async push fanout2'][0]/res['async push'][0]:.3f} "
          f"fanout2 msg={res['async push fanout2'][1]/res['async push'][1]:.3f} "
          f"skew/push={res['skew'][0]/res['async push'][0]:.3f}")


if __name__ == "__main__":
    main()
