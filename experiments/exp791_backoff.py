#!/usr/bin/env python3
"""exp791 transfer I x K: retransmission backoff.

Model: attempt takes 1 time unit. First attempt fails w.p. p0.
After a failure, wait w, retry; retry fails w.p. p(w)=p0*exp(-w/tau),
independent redraw each retry. Latency T = 1 if first succeeds, else
1 + k*(w+1) for k retries.
E[T] = 1 + p0*(w+1)/(1-p(w)).  Waiting helps at w=0 iff tau < p0/(1-p0).
Alternative mechanism: hyperbolic decay p=p0/(1+w/tau).
"""
import math
import random
import statistics


def p_fail(w, tau, p0=0.8, shape="exp"):
    if shape == "exp":
        return p0 * math.exp(-w / tau)
    return p0 / (1 + w / tau)


def mean_T(w, tau, p0=0.8, shape="exp"):
    return 1 + p0 * (w + 1) / (1 - p_fail(w, tau, p0, shape))


def quantile_T(w, tau, prob, p0=0.8, shape="exp"):
    p = p_fail(w, tau, p0, shape)
    if prob <= 1 - p0:
        return 1.0
    k = 1
    while 1 - p0 * p ** k < prob:
        k += 1
    return 1 + k * (w + 1)


def opt_w(tau, p0=0.8, shape="exp", wmax=40.0):
    ws = [i * 0.01 for i in range(int(wmax / 0.01) + 1)]
    return min(ws, key=lambda w: mean_T(w, tau, p0, shape))


def sim(w, tau, reps=200000, seed=791, p0=0.8):
    rng = random.Random(seed)
    p = p_fail(w, tau, p0)
    ts = []
    for _ in range(reps):
        if rng.random() >= p0:
            ts.append(1.0)
        else:
            k = 1
            while rng.random() < p:
                k += 1
            ts.append(1 + k * (w + 1))
    return statistics.mean(ts), statistics.stdev(ts) / math.sqrt(reps)


def main():
    for tau in (0.5, 1, 2, 4, 5, 10):
        wstar = opt_w(tau)
        print(f"tau={tau} w*={wstar:.2f} ETmin={mean_T(wstar, tau):.4f} "
              f"ET0={mean_T(0, tau):.4f} ET(w=tau)={mean_T(tau, tau):.4f}")
    print("flatness tau=1:", [(w, round(mean_T(w, 1), 4))
                              for w in (0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0)])
    print("tau=5 sweep:", [(w, round(mean_T(w, 5), 4))
                           for w in (0, 1, 2, 5, 10, 20)])
    print("tau=4 ET(1)=", round(mean_T(1, 4), 4),
          "min over grid=", round(mean_T(opt_w(4), 4), 4))
    for w in (0, 0.5, 0.8, 1, 2, 3, 5, 10):
        print(f"tau=1 w={w} ET={mean_T(w, 1):.4f} med={quantile_T(w, 1, .5)} "
              f"q90={quantile_T(w, 1, .9)} q99={quantile_T(w, 1, .99)}")
    print("alt hyperbolic tau=1:", [(w, round(mean_T(w, 1, shape='hyp'), 4))
                                    for w in (0, 1, 2, 5, 10)],
          "w*=", opt_w(1, shape="hyp"))
    wstar = opt_w(4, p0=0.9)
    print(f"robust p0=0.9 tau=4 w*={wstar:.2f} ETmin={mean_T(wstar, 4, 0.9):.4f} "
          f"ET0={mean_T(0, 4, 0.9):.4f}")
    m, se = sim(0.8, 1)
    print(f"sim tau=1 w=0.8 reps=200000 mean={m:.4f} SE={se:.4f} "
          f"analytic={mean_T(0.8, 1):.4f} diff/SE={abs(m - mean_T(0.8, 1)) / se:.2f}")
    m, se = sim(5, 5)
    print(f"sim tau=5 w=5 mean={m:.4f} SE={se:.4f} analytic={mean_T(5, 5):.4f}")


if __name__ == "__main__":
    main()
