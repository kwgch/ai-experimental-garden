#!/usr/bin/env python3
"""exp713 transfer D x E: square-root staffing in M/M/c.

Exact birth-death / Erlang B-C computation (no simulation noise).
Service rate mu=1, offered load R, c servers, beta=(c-R)/sqrt(R).
"""
import math


def erlang_b(c, R):
    b = 1.0
    for n in range(1, c + 1):
        b = R * b / (n + R * b)
    return b


def erlang_c(c, R):
    if c <= R:
        return 1.0
    b = erlang_b(c, R)
    rho = R / c
    return b / (1.0 - rho * (1.0 - b))


def stationary(c, R, capacity=None):
    """Stationary distribution of number in system (log-space weights)."""
    if capacity is None:
        # truncate far into the geometric tail
        rho = R / c
        tail = int(math.log(1e-15) / math.log(rho)) + 10 if rho < 1 else 0
        capacity = c + max(tail, 10)
    logw = [0.0]
    for n in range(1, capacity + 1):
        logw.append(logw[-1] + math.log(R) - math.log(min(n, c)))
    m = max(logw)
    w = [math.exp(x - m) for x in logw]
    s = sum(w)
    return [x / s for x in w]


def poisson_tail(k, lam):
    """P(X >= k) for X~Poisson(lam), recurrence from the mode side."""
    # sum pmf below k via recurrence from 0 (lam<=10000 fine in log space)
    logp = -lam
    total_below = math.exp(logp) if k > 0 else 0.0
    for n in range(1, k):
        logp += math.log(lam) - math.log(n)
        total_below += math.exp(logp)
    return 1.0 - total_below


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def hw_alpha(beta):
    return 1.0 / (1.0 + beta * Phi(beta) / phi(beta))


def analyze(c, R):
    pw = erlang_c(c, R)
    b = erlang_b(c, R)
    pi = stationary(c, R)
    mean_busy = sum(min(n, c) * p for n, p in enumerate(pi))
    # median of busy servers
    cum, med_busy = 0.0, c
    busy_dist = [0.0] * (c + 1)
    for n, p in enumerate(pi):
        busy_dist[min(n, c)] += p
    for i, p in enumerate(busy_dist):
        cum += p
        if cum >= 0.5:
            med_busy = i
            break
    mean_wait = pw / (c - R)
    p99_wait = math.log(pw / 0.01) / (c - R) if pw > 0.01 else 0.0
    return dict(c=c, R=R, beta=(c - R) / math.sqrt(R), p_wait=pw, blocking=b,
                poisson_tail=poisson_tail(c, R), mean_busy=mean_busy,
                median_busy=med_busy, util=R / c, mean_wait=mean_wait,
                median_wait=0.0 if pw < 0.5 else math.log(pw / 0.5) / (c - R),
                cond_wait=1.0 / (c - R), p99_wait=p99_wait,
                hw=hw_alpha((c - R) / math.sqrt(R)))


def finite_capacity(c, R, K):
    pi = stationary(c, R, capacity=c + K)
    loss = pi[-1]
    mean_busy = sum(min(n, c) * p for n, p in enumerate(pi))
    return loss, mean_busy


def main():
    for c in (101, 110, 120):
        r = analyze(c, 100.0)
        print(f"c={c} beta={r['beta']:.3f} Pwait={r['p_wait']:.5f} HW={r['hw']:.5f} "
              f"B={r['blocking']:.5f} PoisTail={r['poisson_tail']:.5f} "
              f"B/Pwait={r['blocking']/r['p_wait']:.4f} Pwait/Pois={r['p_wait']/r['poisson_tail']:.3f}")
        print(f"  mean_busy={r['mean_busy']:.4f} median_busy={r['median_busy']} util={r['util']:.4f} "
              f"mean_wait={r['mean_wait']:.5f} median_wait={r['median_wait']:.5f} "
              f"cond_wait={r['cond_wait']:.4f} p99_wait={r['p99_wait']:.4f}")
    loss, mb = finite_capacity(110, 100.0, 10)
    print(f"finite K=10 capacity120 loss={loss:.5f} mean_busy={mb:.4f}")


if __name__ == "__main__":
    main()
