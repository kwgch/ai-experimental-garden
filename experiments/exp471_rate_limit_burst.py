#!/usr/bin/env python3
"""exp471: rate-limiter burst factors: instant vs 1s-window, phase concentration."""
import random
import statistics
from collections import deque


class FixedWindow:
    def __init__(self, limit):
        self.limit = limit
        self.win = None
        self.count = 0

    def accept(self, t):
        w = int(t // 1.0)
        if w != self.win:
            self.win, self.count = w, 0
        if self.count < self.limit:
            self.count += 1
            return True
        return False


class SlidingLog:
    def __init__(self, limit):
        self.limit = limit
        self.times = deque()

    def accept(self, t):
        while self.times and self.times[0] <= t - 1.0:
            self.times.popleft()
        if len(self.times) < self.limit:
            self.times.append(t)
            return True
        return False


class SlidingCounter:
    """Weighted approximation: estimate = prev*(1-frac) + curr."""

    def __init__(self, limit):
        self.limit = limit
        self.win = None
        self.prev = 0
        self.curr = 0

    def accept(self, t):
        w = int(t // 1.0)
        if self.win is None:
            self.win = w
        while w > self.win:
            self.prev = self.curr if w == self.win + 1 else 0
            self.curr = 0
            self.win += 1
        frac = t - w
        if self.prev * (1.0 - frac) + self.curr < self.limit:
            self.curr += 1
            return True
        return False


class TokenBucket:
    def __init__(self, limit):
        self.limit = limit
        self.tokens = float(limit)
        self.last = None

    def accept(self, t):
        if self.last is not None:
            self.tokens = min(self.limit, self.tokens + (t - self.last) * self.limit)
        self.last = t
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


def max_in_window(times, width):
    """Max accepted in any (t-width, t] interval."""
    best = 0
    j = 0
    for i, t in enumerate(times):
        while times[j] <= t - width:
            j += 1
        best = max(best, i - j + 1)
    return best


def run_attempts(limiter, attempts):
    return [t for t in attempts if limiter.accept(t)]


def adversarial(limit=100):
    out = {}
    # fixed: burst just before and just after boundary
    att = [0.999] * 300 + [1.0] * 300
    acc = run_attempts(FixedWindow(limit), att)
    out["fixed_instant"] = max_in_window(acc, 0.01)
    out["fixed_max1s"] = max_in_window(acc, 1.0)
    # sliding log: burst then greedy trickle
    att = [0.0] * 300 + [i * 0.001 for i in range(1, 2000)]
    acc = run_attempts(SlidingLog(limit), att)
    out["log_instant"] = max_in_window(acc, 0.01)
    out["log_max1s"] = max_in_window(acc, 1.0)
    # token bucket: burst then trickle
    att = [0.0] * 300 + [i * 0.001 for i in range(1, 2000)]
    acc = run_attempts(TokenBucket(limit), att)
    out["token_instant"] = max_in_window(acc, 0.01)
    out["token_max1s"] = max_in_window(acc, 1.0)
    # sliding counter, prev concentrated at end
    att = [0.999] * 300 + [1.0 + i * 0.001 for i in range(1000)]
    acc = run_attempts(SlidingCounter(limit), att)
    out["counter_end_instant"] = max_in_window(acc, 0.01)
    out["counter_end_max1s"] = max_in_window(acc, 1.0)
    # sliding counter, prev uniform
    att = [i / limit for i in range(limit)] + [1.0 + i * 0.001 for i in range(1000)]
    acc = run_attempts(SlidingCounter(limit), att)
    out["counter_uniform_max1s"] = max_in_window(acc, 1.0)
    # sliding counter, prev concentrated at start (starvation side)
    att = [0.0] * 300 + [1.0 + i * 0.001 for i in range(1000)]
    acc = run_attempts(SlidingCounter(limit), att)
    out["counter_start_max1s"] = max_in_window(acc, 1.0)
    out["counter_start_accepted_1to2"] = sum(1 for t in acc if 1.0 <= t < 2.0)
    return out


def poisson_phase(kind, limit=100, rate=150.0, duration=200.0, seed=0):
    rng = random.Random(seed)
    lim = FixedWindow(limit) if kind == "fixed" else TokenBucket(limit)
    t = 0.0
    decile_tot = [0] * 10
    decile_rej = [0] * 10
    phases = []
    accepted = 0
    total = 0
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            break
        if t < 5.0:  # warmup
            lim.accept(t)
            continue
        total += 1
        d = min(9, int((t % 1.0) * 10))
        decile_tot[d] += 1
        if lim.accept(t):
            accepted += 1
            phases.append(t % 1.0)
        else:
            decile_rej[d] += 1
    rej = [decile_rej[d] / decile_tot[d] for d in range(10)]
    return {
        "accept_rate": accepted / (duration - 5.0),
        "phase_mean": statistics.mean(phases),
        "rej_deciles": rej,
        "rej_range": max(rej) - min(rej),
    }


def main():
    adv = adversarial(100)
    for k, v in adv.items():
        print(f"adv L100 {k}={v}")
    adv10 = adversarial(10)
    print(f"adv L10 counter_end_max1s={adv10['counter_end_max1s']} "
          f"factor={adv10['counter_end_max1s']/10:.2f} fixed_instant={adv10['fixed_instant']}")
    for kind in ["fixed", "token"]:
        runs = [poisson_phase(kind, seed=s) for s in range(5)]
        print(f"poisson {kind} accept_rate={statistics.mean(r['accept_rate'] for r in runs):.2f} "
              f"phase_mean={statistics.mean(r['phase_mean'] for r in runs):.3f} "
              f"rej_range={statistics.mean(r['rej_range'] for r in runs):.3f} "
              f"rej_first={statistics.mean(r['rej_deciles'][0] for r in runs):.3f} "
              f"rej_last={statistics.mean(r['rej_deciles'][9] for r in runs):.3f}")


if __name__ == "__main__":
    main()
