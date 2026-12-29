"""exp448: AIMD RTT unfairness follow-up (Uncertainty447). Does the
squared unfairness under synchronized loss dissolve through common queue
delay (drop-tail, large buffer) or through loss randomization (RED)?
Delay-based control pins the queue but keeps per-RTT update clocks.
Also single-drop Jain vs N and the discrete overshoot cycle vs N."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def jain(x):
    return sum(x) ** 2 / (len(x) * sum(v * v for v in x))

def aimd_queue(B=250.0, mode="droptail", T=6000.0, dt=0.02, seed=1,
               pmax=0.02, C=100.0, rtts=(1.0, 3.0), beta=0.5,
               target=0.2):
    rng = random.Random(seed)
    w = [20.0, 20.0]; q = 0.0
    hist = [[], []]; qs = []; marks = [0, 0]; cooldown = False
    steps = int(T / dt)
    for s in range(steps):
        d = q / C
        eff = [r + d for r in rtts]
        rates = [w[i] / eff[i] for i in range(2)]
        if s > steps // 2:
            for i in range(2):
                hist[i].append(rates[i])
            qs.append(q)
        q = min(B, max(0.0, q + (sum(rates) - C) * dt)) if B > 0 else 0.0
        if mode == "delay":
            for i in range(2):
                w[i] = max(1.0, w[i] + dt / eff[i] * 10.0 * (target - d) / target)
        else:
            for i in range(2):
                w[i] += dt / eff[i]  # +1 window per effective RTT
        if mode == "droptail":
            if q >= B and not cooldown:
                w = [v * beta for v in w]; cooldown = True
            if q < 0.9 * B:
                cooldown = False
        elif mode in ("red", "random"):
            p = pmax * (q / B) if mode == "red" and B > 0 else pmax
            for i in range(2):
                if rng.random() < 1.0 - math.exp(-rates[i] * p * dt):
                    w[i] *= beta; marks[i] += 1
    means = [statistics.mean(h) for h in hist]
    return dict(rates=means, ratio=means[0] / means[1],
                util=sum(means) / C, q_mean=statistics.mean(qs),
                q_med=statistics.median(qs), marks=marks)

def show(label, r):
    print(f"{label} rates={[round(x, 2) for x in r['rates']]} "
          f"ratio={r['ratio']:.4f} util={r['util']:.4f} "
          f"q_mean={r['q_mean']:.1f} q_med={r['q_med']:.1f} "
          f"marks={r['marks']}", flush=True)
    return r

def random_drop(N=20, C=1000.0, rounds=30000, seed=1):
    rng = random.Random(seed)
    w = [0.91 * C] + [0.09 * C / (N - 1)] * (N - 1)
    utils = []; jains = []
    for _ in range(rounds):
        utils.append(sum(w) / C); jains.append(jain(w))
        if sum(w) > C:
            r = rng.random() * sum(w); acc = 0.0
            for i, v in enumerate(w):
                acc += v
                if r <= acc:
                    w[i] *= 0.5; break
        else:
            w = [v + 1.0 for v in w]
    tail = slice(len(utils) // 2, None)
    return dict(util=statistics.mean(utils[tail]),
                jain_mean=statistics.mean(jains[tail]),
                jain_med=statistics.median(jains[tail]))

def sync_overshoot(N, C=100.0, alpha=1.0, beta=0.5, rounds=40000):
    w = [C / N] * N; utils = []
    for _ in range(rounds):
        utils.append(sum(w) / C)
        if sum(w) > C:
            w = [v * beta for v in w]
        else:
            w = [v + alpha for v in w]
    tail = utils[len(utils) // 2:]
    return statistics.mean(tail), statistics.median(tail)

def main():
    T = 6000.0 if SCALE >= 0.5 else 1500.0
    seeds = [1, 2, 3] if SCALE >= 0.5 else [1]
    for B in [10, 100, 250, 500, 1000, 2000]:
        r = show(f"droptail B{B}", aimd_queue(B=B, mode="droptail", T=T))
        d = r["q_mean"] / 100.0
        pred = ((3 + d) / (1 + d)) ** 2
        print(f"droptail B{B} effrtt_sq_pred={pred:.4f} "
              f"ratio_over_pred={r['ratio'] / pred:.4f}", flush=True)
    for B in [10, 100, 250, 1000]:
        rs = [aimd_queue(B=B, mode="red", T=T, seed=s) for s in seeds]
        for s, r in zip(seeds, rs):
            show(f"red B{B} seed{s}", r)
        print(f"red B{B} summary ratio_mean="
              f"{statistics.mean([r['ratio'] for r in rs]):.4f} "
              f"ratio_sd={statistics.pstdev([r['ratio'] for r in rs]):.4f} "
              f"util_mean={statistics.mean([r['util'] for r in rs]):.4f}",
              flush=True)
    show("random_fixed_p0.001 B100",
         aimd_queue(B=100, mode="random", pmax=0.001, T=T, seed=7))
    for target in [0.05, 0.2, 1.0]:
        show(f"delay target{target}",
             aimd_queue(B=2000, mode="delay", target=target, T=T))
    show("droptail beta0.75 B500",
         aimd_queue(B=500, mode="droptail", beta=0.75, T=T))
    show("droptail rtt1v2 B20",
         aimd_queue(B=20, mode="droptail", rtts=(1.0, 2.0), T=T))
    rs = [aimd_queue(B=250, mode="red", rtts=(1.0, 2.0), T=T, seed=s)
          for s in seeds]
    print(f"red rtt1v2 B250 ratio_mean="
          f"{statistics.mean([r['ratio'] for r in rs]):.4f}", flush=True)
    R = 30000 if SCALE >= 0.5 else 8000
    for N in [5, 20, 80]:
        rs = [random_drop(N=N, rounds=R, seed=s) for s in seeds]
        print(f"singledrop N{N} util={statistics.mean([r['util'] for r in rs]):.4f} "
              f"jain_mean={statistics.mean([r['jain_mean'] for r in rs]):.4f} "
              f"jain_med={statistics.mean([r['jain_med'] for r in rs]):.4f} "
              f"jain_sd={statistics.pstdev([r['jain_mean'] for r in rs]):.4f}",
              flush=True)
    for N in [25, 50, 60, 75, 100, 120, 150, 200, 300]:
        mean, med = sync_overshoot(N)
        print(f"overshoot N{N} util_mean={mean:.4f} util_med={med:.4f}",
              flush=True)

if __name__ == "__main__":
    main()
