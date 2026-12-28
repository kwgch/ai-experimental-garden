"""exp379: gossip push/pull/push-pull dissemination rounds and tail.

n nodes, 1 initially informed, synchronous rounds. Push: each informed
contacts one uniform random other node. Pull: each uninformed contacts
one uniform random other node. Push-pull: both. Centres script-checked
before predicting: n=2000, log2 n=10.97, ln n=7.60, push centre
log2 n + ln n = 18.57, pull centre log2 n + log2 ln n = 13.89.
Alternative mechanism: deterministic tree broadcast (ceil(log2 n)=11
rounds, n-1 messages, no redundancy). Robustness: skewed contact
targets target=int(n*u^8) (low-probability nodes) and 10% dead nodes.
Headline noise: mean/median/sd/SE over reps; tail rounds separated
(50%/99%/100% arrival) because the mean is tail-dominated for push.
Adversarial note: synchronous rounds and uniform contacts; async
timing, degree heterogeneity and churn can move constants.
"""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))


def run_one(n, mode, rng, fanout=1, skew=0, dead_frac=0.0, cap=300):
    alive = [rng.random() >= dead_frac for _ in range(n)]
    alive[0] = True
    total_alive = sum(alive)
    informed = bytearray(n)
    informed[0] = 1
    count = 1
    messages = 0
    marks = {}
    for rnd in range(1, cap + 1):
        newly = []
        if mode in ("push", "pushpull"):
            for i in range(n):
                if not informed[i]:
                    continue
                for _ in range(fanout):
                    messages += 1
                    if skew:
                        t = int(n * rng.random() ** skew)
                    else:
                        t = int(n * rng.random())
                    if t != i and alive[t] and not informed[t]:
                        newly.append(t)
        if mode in ("pull", "pushpull"):
            for i in range(n):
                if informed[i] or not alive[i]:
                    continue
                messages += 1
                t = int(n * rng.random())
                if t != i and informed[t]:
                    newly.append(i)
        for t in newly:
            if not informed[t]:
                informed[t] = 1
                count += 1
        for frac, key in ((0.5, "r50"), (0.99, "r99")):
            if key not in marks and count >= frac * total_alive:
                marks[key] = rnd
        if count >= total_alive:
            marks["r100"] = rnd
            break
    else:
        marks["r100"] = cap
    marks.setdefault("r50", cap)
    marks.setdefault("r99", cap)
    return marks["r50"], marks["r99"], marks["r100"], messages


def summarize(label, rows, n):
    r50 = [r[0] for r in rows]; r99 = [r[1] for r in rows]
    r100 = [r[2] for r in rows]; msg = [r[3] / n for r in rows]
    sd = statistics.pstdev(r100)
    print(f"{label}: r50={statistics.mean(r50):.2f} r99={statistics.mean(r99):.2f} "
          f"r100 mean={statistics.mean(r100):.3f} median={statistics.median(r100):.1f} "
          f"sd={sd:.3f} SE={sd / math.sqrt(len(rows)):.3f} max={max(r100)} "
          f"tail99to100={statistics.mean(r100) - statistics.mean(r99):.2f} "
          f"msg/n mean={statistics.mean(msg):.3f} median={statistics.median(msg):.3f}")
    return statistics.mean(r100), statistics.mean(msg)


def main():
    n = 2000
    reps = max(20, int(400 * SCALE))
    print(f"n={n} reps={reps} log2n={math.log2(n):.2f} lnn={math.log(n):.2f}")
    results = {}
    for label, mode, kw in [
        ("push", "push", {}),
        ("pull", "pull", {}),
        ("pushpull", "pushpull", {}),
        ("push fanout2", "push", {"fanout": 2}),
        ("push skew8", "push", {"skew": 8}),
        ("push dead10%", "push", {"dead_frac": 0.10}),
    ]:
        rows = [run_one(n, mode, random.Random(1000 * s + hash(label) % 997), **kw)
                for s in range(reps)]
        results[label] = summarize(label, rows, n)
    print(f"tree broadcast alt: rounds={math.ceil(math.log2(n))} msg/n={(n - 1) / n:.3f}")
    print(f"ratios: pull/push={results['pull'][0] / results['push'][0]:.3f} "
          f"pushpull/push={results['pushpull'][0] / results['push'][0]:.3f} "
          f"fanout2 rounds={results['push fanout2'][0] / results['push'][0]:.3f} "
          f"fanout2 msg={results['push fanout2'][1] / results['push'][1]:.3f} "
          f"skew8={results['push skew8'][0] / results['push'][0]:.3f} "
          f"dead10={results['push dead10%'][0] / results['push'][0]:.3f}")


if __name__ == "__main__":
    main()
