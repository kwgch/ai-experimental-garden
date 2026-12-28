"""exp380: AIMD RTT unfairness with buffer / queue delay (Uncertainty379).

Extends exp377 fluid AIMD. Variants:
- inflight trigger: sync halving when sum W = K (not sum rate = C).
- fixed common queue delay d: effective RTT r_i + d, sync ratio
  ((4+d)/(1+d))^2, random-loss ratio (4+d)/(1+d) (centres checked:
  d=3 -> 3.0625 / 1.75).
- endogenous queue: bottleneck C=100, buffer B packets, queue delay
  d in [0, B/C]; x_i = W_i/(r_i+d), dW_i/dt = 1/(r_i+d);
  dd/dt = (sum x - C)/C clipped to [0, B/C]; when d hits cap and
  sum x > C, all windows halve (drop-tail sync). Euler dt=0.002.
- pacing alternative: rate AIMD dx_i/dt = a_i (a=1 equal, or 1/r_i),
  sync halving at sum x = C; ratio 1 or 4 by construction of cycle.
- partial sync q=0.5 at d=3 (centre sqrt(3.0625*1.75)=2.32).
Headline noise: deterministic variants exact in-model; partial sync
seed sd. Adversarial note: fluid windows, no packet granularity,
no AQM (RED/CoDel would drop earlier and change d distribution),
single bottleneck, drop-tail sync assumed at buffer-full.
"""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))
C = 100.0


def sync_trigger(rtts, trigger, K, cycles=4000, beta=0.5):
    """trigger='rate': halve when sum W/r = K. 'inflight': sum W = K.
    'delay': rtts already include d, rate trigger at C."""
    n = len(rtts)
    W = [1.0] * n
    area = [0.0] * n
    total_t = 0.0
    warm = cycles // 5
    for cyc in range(cycles):
        if trigger == "inflight":
            cur = sum(W); slope = sum(1.0 / r for r in rtts)
        else:
            cur = sum(W[i] / rtts[i] for i in range(n))
            slope = sum(1.0 / rtts[i] ** 2 for i in range(n))
        t = max(0.0, (K - cur) / slope)
        if cyc >= warm:
            for i in range(n):
                area[i] += (W[i] / rtts[i]) * t + 0.5 * t * t / rtts[i] ** 2
            total_t += t
        W = [(W[i] + t / rtts[i]) * beta for i in range(n)]
    return [a / total_t for a in area]


def partial_sync(rtts, q=0.5, cycles=20000, seed=1):
    rng = random.Random(seed)
    n = len(rtts)
    W = [1.0] * n
    area = [0.0] * n
    total_t = 0.0
    warm = cycles // 5
    for cyc in range(cycles):
        cur = sum(W[i] / rtts[i] for i in range(n))
        slope = sum(1.0 / rtts[i] ** 2 for i in range(n))
        t = max(0.0, (C - cur) / slope)
        if cyc >= warm:
            for i in range(n):
                area[i] += (W[i] / rtts[i]) * t + 0.5 * t * t / rtts[i] ** 2
            total_t += t
        W = [W[i] + t / rtts[i] for i in range(n)]
        dropped = [rng.random() < q for _ in range(n)]
        if not any(dropped):
            dropped[max(range(n), key=lambda i: W[i] / rtts[i])] = True
        W = [W[i] * 0.5 if dropped[i] else W[i] for i in range(n)]
    return [a / total_t for a in area]


def endogenous(rtts, B, horizon=4000.0, dt=0.002):
    """Euler fluid queue. Returns avg rates, util, mean d, drops."""
    n = len(rtts)
    W = [10.0] * n
    d = 0.0
    dmax = B / C
    area = [0.0] * n
    d_area = 0.0
    warm = horizon * 0.2
    t = 0.0
    drops = 0
    cooldown = 0.0
    while t < horizon:
        eff = [rtts[i] + d for i in range(n)]
        x = [W[i] / eff[i] for i in range(n)]
        sx = sum(x)
        if t >= warm:
            for i in range(n):
                area[i] += x[i] * dt
            d_area += d * dt
        # queue dynamics
        if B == 0:
            if sx >= C and cooldown <= 0:
                W = [w * 0.5 for w in W]
                drops += 1
                cooldown = 0.05
        else:
            d = min(dmax, max(0.0, d + (sx - C) / C * dt))
            if d >= dmax - 1e-12 and sx > C and cooldown <= 0:
                W = [w * 0.5 for w in W]
                drops += 1
                cooldown = 0.05
        cooldown -= dt
        for i in range(n):
            W[i] += dt / eff[i]
        t += dt
    span = horizon - warm
    xs = [a / span for a in area]
    return xs, sum(xs) / C, d_area / span, drops


def pacing(rtts, mode, cycles=4000):
    """Rate AIMD: dx_i/dt = a_i, halve all at sum x = C."""
    a = [1.0] * len(rtts) if mode == "equal" else [1.0 / r for r in rtts]
    x = [1.0] * len(rtts)
    area = [0.0] * len(rtts)
    total_t = 0.0
    warm = cycles // 5
    for cyc in range(cycles):
        t = max(0.0, (C - sum(x)) / sum(a))
        if cyc >= warm:
            for i in range(len(rtts)):
                area[i] += x[i] * t + 0.5 * a[i] * t * t
            total_t += t
        x = [(x[i] + a[i] * t) * 0.5 for i in range(len(rtts))]
    return [v / total_t for v in area]


def random_loss_ratio(rtts, p=0.001, horizon=200000.0, seed=1):
    """From exp377: time-avg W is r-independent, x = W/r."""
    out = []
    for i, r in enumerate(rtts):
        rng = random.Random(seed + i)
        W, t, area = 10.0, 0.0, 0.0
        warm = horizon * 0.1
        while t < horizon:
            e = rng.expovariate(1.0)
            dt = -W * r + math.sqrt((W * r) ** 2 + 2 * r * e * r / p)
            dt = min(dt, horizon - t)
            if t + dt > warm:
                a0 = max(t, warm) - t
                area += W * (dt - a0) + (dt * dt - a0 * a0) / (2 * r)
            W += dt / r
            t += dt
            if t < horizon:
                W *= 0.5
        out.append((area / (horizon - warm)) / r)
    return out


def main():
    cyc = int(4000 * SCALE) or 400
    xs = sync_trigger([1, 4], "inflight", 118.0, cycles=cyc)
    print(f"inflight K118: x={[round(v,3) for v in xs]} ratio={xs[0]/xs[1]:.3f} util={sum(xs)/C:.4f}")
    for d in (0, 1, 3, 9, 27):
        xs = sync_trigger([1 + d, 4 + d], "rate", C, cycles=cyc)
        print(f"fixed d={d}: sync ratio={xs[0]/xs[1]:.4f} util={sum(xs)/C:.4f}")
    xs = random_loss_ratio([4, 7], horizon=200000.0 * SCALE or 20000.0)
    print(f"fixed d=3 random-loss: x={[round(v,3) for v in xs]} ratio={xs[0]/xs[1]:.3f}")
    horizon = 4000.0 * SCALE or 400.0
    for B in (0, 100, 300, 900, 2700):
        xs, util, dmean, drops = endogenous([1, 4], B, horizon=horizon)
        print(f"endogenous B={B} dmax={B/C:.1f}: x={[round(v,3) for v in xs]} "
              f"ratio={xs[0]/xs[1]:.3f} util={util:.4f} d_mean={dmean:.3f} drops={drops}")
    xs, util, dmean, drops = endogenous([1, 8], 900, horizon=horizon)
    print(f"endogenous r1v8 B=900: x={[round(v,3) for v in xs]} ratio={xs[0]/xs[1]:.3f} "
          f"util={util:.4f} d_mean={dmean:.3f} drops={drops}")
    for mode in ("equal", "inv_r"):
        xs = pacing([1, 4], mode, cycles=cyc)
        print(f"pacing {mode}: x={[round(v,3) for v in xs]} ratio={xs[0]/xs[1]:.3f} util={sum(xs)/C:.4f}")
    ratios = []
    for seed in range(8):
        xs = partial_sync([4, 7], cycles=int(20000 * SCALE) or 2000, seed=seed)
        ratios.append(xs[0] / xs[1])
    print(f"partial q0.5 d=3 ratio mean={statistics.mean(ratios):.3f} "
          f"sd={statistics.pstdev(ratios):.3f} seeds={[round(v,2) for v in ratios]}")


if __name__ == "__main__":
    main()
