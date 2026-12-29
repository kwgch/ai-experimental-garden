"""exp445: AIMD congestion control. Fairness comes from additive increase
(MIMD preserves Jain index exactly under synchronized drops), utilization
is (1+beta)/2, RTT unfairness is squared under synchronized loss but
1/RTT under random per-packet loss, and fixed alpha breaks by collective
overshoot when N*alpha ~ C. Alternative mechanism: MIMD. Robustness:
alpha scaling 1/N at N=100."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def jain(x):
    return sum(x) ** 2 / (len(x) * sum(v * v for v in x))

def sync(init, C=100.0, alpha=1.0, beta=0.5, rounds=20000, mode="aimd"):
    w = list(init); utils = []; jains = []; t99 = None; cycles = 0
    for t in range(rounds):
        utils.append(sum(w) / C); jains.append(jain(w))
        if t99 is None and jain(w) > 0.99:
            t99 = t
        if sum(w) > C:
            cycles += 1
            w = [v * beta for v in w]
        elif mode == "mimd":
            w = [v * 1.05 for v in w]
        else:
            w = [v + alpha for v in w]
    tail = utils[-5000:] if len(utils) >= 5000 else utils[len(utils)//2:]
    return dict(util_mean=statistics.mean(tail), util_med=statistics.median(tail),
                jain_final=jain(w), t99=t99, cycles=cycles)

def random_drop(N=20, C=1000.0, rounds=20000, seed=1):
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
    return dict(util_mean=statistics.mean(utils[-5000:]),
                jain_mean=statistics.mean(jains[-5000:]),
                jain_med=statistics.median(jains[-5000:]))

def rtt_sync(rtts, C=100.0, T=2000.0, dt=0.01):
    w = [10.0] * len(rtts); hist = [[] for _ in rtts]
    steps = int(T / dt)
    for s in range(steps):
        rates = [w[i] / rtts[i] for i in range(len(w))]
        if s > steps // 2:
            for i, r in enumerate(rates):
                hist[i].append(r)
        if sum(rates) > C:
            w = [v * 0.5 for v in w]
        else:
            w = [w[i] + dt / rtts[i] for i in range(len(w))]
    means = [statistics.mean(h) for h in hist]
    return dict(rates=means, ratio=means[0] / means[-1],
                util=sum(means) / C)

def random_loss(p=1e-5, rounds=2000000, seed=1):
    rng = random.Random(seed); w = 10.0; vals = []; losses = 0
    for t in range(rounds):
        if t >= rounds // 2:
            vals.append(w)
        if rng.random() < 1.0 - math.exp(-p * w):
            losses += 1; w *= 0.5
        else:
            w += 1.0
    m = statistics.mean(vals); med = statistics.median(vals)
    return dict(mean=m, median=med, coeff=m * math.sqrt(p),
                mean_med=m / med, losses=losses)

def main():
    R = 20000 if SCALE >= 0.5 else 4000
    r = sync([0.91 * 4000] + [0.09 * 4000 / 39] * 39, C=4000.0, rounds=R)
    print(f"sync N40 C4000 util_mean={r['util_mean']:.4f} util_med={r['util_med']:.4f} "
          f"jain={r['jain_final']:.6f} t99={r['t99']} cycles={r['cycles']}", flush=True)
    init5 = [50.0, 20.0, 15.0, 10.0, 5.0]
    print(f"jain_init5={jain(init5):.4f}", flush=True)
    for mode in ["mimd", "aimd"]:
        r = sync(init5, rounds=R, mode=mode)
        print(f"{mode} N5 util_mean={r['util_mean']:.4f} jain={r['jain_final']:.4f} "
              f"t99={r['t99']}", flush=True)
    r = sync([90.0, 10.0], alpha=0.25, beta=0.75, rounds=R)
    print(f"beta0.75 alpha0.25 util_mean={r['util_mean']:.4f} util_med={r['util_med']:.4f} "
          f"t99={r['t99']}", flush=True)
    seeds = [1, 2, 3] if SCALE >= 0.5 else [1]
    rs = [random_drop(seed=s, rounds=R) for s in seeds]
    for s, r in zip(seeds, rs):
        print(f"randdrop N20 seed={s} util={r['util_mean']:.4f} "
              f"jain_mean={r['jain_mean']:.4f} jain_med={r['jain_med']:.4f}", flush=True)
    print(f"randdrop_summary util={statistics.mean([r['util_mean'] for r in rs]):.4f} "
          f"jain_mean={statistics.mean([r['jain_mean'] for r in rs]):.4f} "
          f"jain_med={statistics.mean([r['jain_med'] for r in rs]):.4f}", flush=True)
    r = rtt_sync([1.0, 3.0], T=2000.0 if SCALE >= 0.5 else 400.0)
    print(f"rtt 1v3 rates={[round(x,3) for x in r['rates']]} ratio={r['ratio']:.4f} "
          f"util={r['util']:.4f}", flush=True)
    r = random_loss(rounds=2000000 if SCALE >= 0.5 else 200000)
    print(f"loss p1e-5 mean={r['mean']:.2f} median={r['median']:.2f} "
          f"coeff={r['coeff']:.4f} mean_med={r['mean_med']:.4f} losses={r['losses']}",
          flush=True)
    for alpha in [1.0, 0.01]:
        r = sync([51.0] + [49.0 / 99] * 99, C=100.0, alpha=alpha, rounds=R)
        print(f"N100 C100 alpha={alpha} util_mean={r['util_mean']:.4f} "
              f"util_med={r['util_med']:.4f} jain={r['jain_final']:.6f} t99={r['t99']}",
              flush=True)
    r = sync([90.0, 10.0], alpha=1.0, beta=0.9375, rounds=R)
    print(f"beta0.9375 util_mean={r['util_mean']:.4f} util_med={r['util_med']:.4f} "
          f"t99={r['t99']}", flush=True)

if __name__ == "__main__":
    main()
