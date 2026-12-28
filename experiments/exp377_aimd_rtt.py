"""exp377: AIMD RTT unfairness exponent depends on loss synchronization.

Fluid model (stated, not packet TCP): flow i has window W_i, RTT r_i,
rate x_i = W_i / r_i, additive increase alpha_i per RTT so
dW_i/dt = alpha_i / r_i (alpha_i = r_i^k, k=0 is standard Reno-like).
Random loss: per-packet loss prob p, hazard p*x_i = p*W_i/r_i, halving.
  Time change tau=t/r_i makes the W process r-independent, so x ~ 1/r.
Synchronized loss: when sum x_i = C, all flows multiply by beta.
  Cycle T: Wpeak_i = alpha_i*T/((1-beta)*r_i), xavg_i ~ alpha_i/r_i^2,
  so standard alpha=1 gives x ~ 1/r^2 (ratio 16 for r=1 vs 4).
Centres script-checked before predicting (T=47.06, x=70.59/4.41, util
0.75; alpha=r^k ratio 4^(2-k); beta=0.7 util 0.85).
Alternative mechanisms: partial synchronization (each flow halves w.p.
q=0.5 at capacity) and dominant-only drop. Robustness: r ratio 2/8,
4 flows r=1,2,4,8, beta=0.7. Headline noise: seed sd for stochastic
variants; deterministic variants are exact within the model.
Adversarial note: no queueing delay (RTT fixed), no pacing, no slow
start; real drop-tail with a large buffer changes the trigger from
sum-rate to sum-inflight and can move the exponent.
"""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))


def sync_run(rtts, C=100.0, beta=0.5, alpha_pow=0, mode="all", q=0.5,
             cycles=4000, seed=1):
    """Event cycles: evolve until sum x = C, then apply drop mode."""
    rng = random.Random(seed)
    n = len(rtts)
    alpha = [r ** alpha_pow for r in rtts]
    W = [1.0] * n
    area = [0.0] * n  # integral of x_i dt
    total_t = 0.0
    warm = cycles // 5
    for cyc in range(cycles):
        x = [W[i] / rtts[i] for i in range(n)]
        slope = sum(alpha[i] / rtts[i] ** 2 for i in range(n))  # d(sum x)/dt
        t = max(0.0, (C - sum(x)) / slope)
        if cyc >= warm:
            for i in range(n):
                area[i] += x[i] * t + 0.5 * alpha[i] / rtts[i] ** 2 * t * t
            total_t += t
        for i in range(n):
            W[i] += alpha[i] / rtts[i] * t
        if mode == "all":
            W = [w * beta for w in W]
        elif mode == "dominant":
            j = max(range(n), key=lambda i: W[i] / rtts[i])
            W[j] *= beta
        elif mode == "partial":
            dropped = [rng.random() < q for _ in range(n)]
            if not any(dropped):
                dropped[max(range(n), key=lambda i: W[i] / rtts[i])] = True
            W = [W[i] * beta if dropped[i] else W[i] for i in range(n)]
        else:
            raise ValueError(mode)
    return [a / total_t for a in area]


def random_loss_mean_W(r, p=0.001, horizon=200000.0, seed=1):
    """Exact event-driven: hazard p*W/r, dW/dt=1/r between losses.

    Cumulative hazard over dt: (p/r)(W dt + dt^2/(2r)) = Exp(1); solve
    the quadratic. Returns time-average W.
    """
    rng = random.Random(seed)
    W, t, area = 10.0, 0.0, 0.0
    warm_t = horizon * 0.1
    while t < horizon:
        e = rng.expovariate(1.0)
        # dt^2/(2r) + W dt - e r/p = 0
        dt = -W * r + math.sqrt((W * r) ** 2 + 2 * r * e * r / p)
        dt = min(dt, horizon - t)
        if t + dt > warm_t:
            # integral of W over [max(t,warm), t+dt]
            a = max(t, warm_t) - t
            area += W * (dt - a) + (dt * dt - a * a) / (2 * r)
        W += dt / r
        t += dt
        if t < horizon:
            W *= 0.5
    return area / (horizon - warm_t)


def fmt(xs):
    tot = sum(xs)
    return ("x=[" + ",".join(f"{v:.3f}" for v in xs) + "] shares=["
            + ",".join(f"{v/tot:.4f}" for v in xs) + f"] util={tot/100:.4f}")


def main():
    cyc = int(4000 * SCALE) or 400
    print(f"cycles={cyc} C=100")
    for rtts in [(1, 4), (1, 2), (1, 8), (1, 2, 4, 8)]:
        xs = sync_run(list(rtts), cycles=cyc)
        print(f"sync r={rtts}: {fmt(xs)} ratio={xs[0]/xs[-1]:.3f}")
    xs = sync_run([1, 4], beta=0.7, cycles=cyc)
    print(f"sync beta0.7 r=(1,4): {fmt(xs)} ratio={xs[0]/xs[1]:.3f}")
    for k in (1, 2):
        xs = sync_run([1, 4], alpha_pow=k, cycles=cyc)
        print(f"sync alpha=r^{k}: {fmt(xs)} ratio={xs[0]/xs[1]:.3f}")
    xs = sync_run([1, 4], mode="dominant", cycles=int(20000 * SCALE) or 2000)
    print(f"dominant-only r=(1,4): {fmt(xs)} ratio={xs[0]/xs[1]:.3f}")
    ratios = []
    for seed in range(8):
        xs = sync_run([1, 4], mode="partial", q=0.5,
                      cycles=int(20000 * SCALE) or 2000, seed=seed)
        ratios.append(xs[0] / xs[1])
    print(f"partial q0.5 ratio mean={statistics.mean(ratios):.3f} "
          f"sd={statistics.pstdev(ratios):.3f} seeds={[round(v,2) for v in ratios]}")
    horizon = 200000.0 * SCALE or 20000.0
    for rtts in [(1, 4), (1, 8), (1, 2, 4, 8)]:
        means, ratios = [], []
        for seed in range(6):
            Ws = [random_loss_mean_W(r, horizon=horizon, seed=100 * seed + i)
                  for i, r in enumerate(rtts)]
            xs = [Ws[i] / rtts[i] for i in range(len(rtts))]
            means.append(Ws)
            ratios.append(xs[0] / xs[-1])
        avgW = [statistics.mean(m[i] for m in means) for i in range(len(rtts))]
        xs = [avgW[i] / rtts[i] for i in range(len(rtts))]
        print(f"random p0.001 r={rtts}: avgW={[round(v,2) for v in avgW]} "
              f"{fmt(xs)} ratio_mean={statistics.mean(ratios):.3f} "
              f"ratio_sd={statistics.pstdev(ratios):.3f}")


if __name__ == "__main__":
    main()
