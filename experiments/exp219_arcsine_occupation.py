"""exp219: random-walk occupation time and the arcsine laws.

Centre check: n=10000 steps, positions S_1..S_n, A=#{S_k>0}/n is a
bounded fraction; mean/median/sd and tail masses reported separately
(U-shaped law, so sd/tails are the headline, not the mean).
Alternatives: (i) CLT concentration (sd~0.005, P(A>0.9)~0),
(ii) uniform occupation for the free walk.
Robustness: bridge S_n=0 (uniform occupation predicted), drift p=0.55,
lazy walk (stay prob 0.5).
"""
import sys

import numpy as np

N = 10000


def occupation(steps):
    """steps: (trials, n) increments. Returns A, last-zero frac, returns."""
    s = np.cumsum(steps, axis=1)
    a = (s > 0).mean(axis=1)
    zeros = s == 0
    returns = zeros.sum(axis=1)
    # last zero position (1-indexed); 0 if none
    idx = np.where(zeros, np.arange(1, s.shape[1] + 1), 0)
    last = idx.max(axis=1) / s.shape[1]
    return a, last, returns


def summarise(label, a, last=None, returns=None):
    se = a.std(ddof=1) / np.sqrt(len(a))
    print(f"{label}: A mean={a.mean():.4f} SE={se:.4f} median={np.median(a):.4f} "
          f"sd={a.std(ddof=1):.4f} P(A>0.9)={(a > 0.9).mean():.4f} "
          f"P(A<0.1)={(a < 0.1).mean():.4f} "
          f"P(0.4<A<0.6)={((a > 0.4) & (a < 0.6)).mean():.4f}")
    if last is not None:
        print(f"{label}: last-zero P(L/n<0.1)={(last < 0.1).mean():.4f} "
              f"P(L/n>0.9)={(last > 0.9).mean():.4f} "
              f"returns/sqrt(n) mean={returns.mean() / np.sqrt(N):.4f} "
              f"median={np.median(returns) / np.sqrt(N):.4f}")


def run_chunks(make_steps, trials, chunk=1000):
    """make_steps(rng, count) -> steps; chunked to bound memory."""
    aa, ll, rr = [], [], []
    done = 0
    while done < trials:
        c = min(chunk, trials - done)
        a, last, returns = occupation(make_steps(c))
        aa.append(a); ll.append(last); rr.append(returns)
        done += c
    return np.concatenate(aa), np.concatenate(ll), np.concatenate(rr)


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    trials = int(20000 * scale)
    rng = np.random.default_rng(219001)
    a, last, returns = run_chunks(
        lambda c: rng.choice([-1, 1], size=(c, N)), trials)
    summarise("free", a, last, returns)

    rng2 = np.random.default_rng(219002)
    a2, _, _ = run_chunks(
        lambda c: rng2.choice([-1, 1], size=(c, N)), trials // 2)
    summarise("free seed2", a2)

    rngb = np.random.default_rng(219003)
    base = np.concatenate([np.ones(N // 2, dtype=int), -np.ones(N // 2, dtype=int)])
    ab, _, _ = run_chunks(
        lambda c: np.array([rngb.permutation(base) for _ in range(c)]), trials)
    summarise("bridge", ab)

    rngd = np.random.default_rng(219004)
    ad, _, _ = run_chunks(
        lambda c: np.where(rngd.random((c, N)) < 0.55, 1, -1), trials // 2)
    summarise("drift p=0.55", ad)

    rngl = np.random.default_rng(219005)
    def lazy(c):
        u = rngl.random((c, N))
        return np.where(u < 0.25, 1, np.where(u < 0.5, -1, 0))
    al, _, _ = run_chunks(lazy, trials // 2)
    summarise("lazy stay0.5", al)


if __name__ == "__main__":
    main()
