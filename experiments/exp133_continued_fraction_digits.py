"""exp133: Continued-fraction digits under the Gauss map.

Digits a_i of x in (0,1) via x -> {1/x}.  Under the Gauss invariant
measure dx/((1+x) ln 2), P(a=k)=log2((k+1)^2/(k(k+2))) has a 1/k^2
tail: the mean diverges, the median is 2, the geometric mean tends to
Khinchin's constant, and denominators grow at Levy's constant rate.
Robustness: uniform initial values (first digit remembers the measure).
"""
import math
import random
import statistics


def digit_prob(k):
    return math.log2((k + 1) ** 2 / (k * (k + 2)))


def truncated_mean(m):
    # E[min(a, m)] = sum_{k=1}^m P(a >= k) = log2(m+1)
    return math.log2(m + 1)


def orbit_digits(x, n):
    out = []
    for _ in range(n):
        if x <= 0.0:
            break
        inv = 1.0 / x
        a = int(inv)
        out.append(a)
        x = inv - a
    return out


def denominator(digits):
    q_prev, q = 1, digits[0]
    for a in digits[1:]:
        q_prev, q = q, a * q + q_prev
    return q


def run(seed, orbits=20000, ndig=200):
    rng = random.Random(seed)
    pooled = []
    log_q100 = []
    cond_next1 = cond_total = 0
    for _ in range(orbits):
        x = 2.0 ** rng.random() - 1.0  # Gauss measure inverse CDF
        d = orbit_digits(x, ndig)
        pooled.extend(d)
        log_q100.append(math.log(denominator(d[:100])) / 100.0)
        for a, b in zip(d, d[1:]):
            if a >= 10:
                cond_total += 1
                cond_next1 += (b == 1)
    n = len(pooled)
    return {
        "n_digits": n,
        "p1": sum(1 for a in pooled if a == 1) / n,
        "p_ge10": sum(1 for a in pooled if a >= 10) / n,
        "median": statistics.median(pooled),
        "trunc100": sum(min(a, 100) for a in pooled) / n,
        "geo_mean": math.exp(sum(math.log(a) for a in pooled) / n),
        "log_q100_mean": statistics.mean(log_q100),
        "log_q100_se": statistics.pstdev(log_q100) / math.sqrt(len(log_q100)),
        "cond_next1_given_ge10": cond_next1 / cond_total,
        "cond_total": cond_total,
    }


def uniform_first(seed, orbits=20000):
    rng = random.Random(seed)
    first1 = digit50_1 = 0
    for _ in range(orbits):
        d = orbit_digits(rng.random(), 60)
        first1 += (d[0] == 1)
        digit50_1 += (d[49] == 1)
    return first1 / orbits, digit50_1 / orbits


def main():
    for seed, orbits in [(133, 20000), (9133, 8000)]:
        r = run(seed, orbits)
        print(f"gauss seed={seed} orbits={orbits} digits={r['n_digits']}", flush=True)
        for k, v in r.items():
            print(f"  {k}={v}", flush=True)
    f1, d50 = uniform_first(233)
    print(f"uniform first_digit_p1={f1} digit50_p1={d50}", flush=True)
    print(f"theory p1={digit_prob(1)} p_ge10={math.log2(11/10)} "
          f"trunc100={truncated_mean(100)} khinchin=2.6854219587 "
          f"log_levy={math.pi**2/(12*math.log(2))}", flush=True)


if __name__ == "__main__":
    main()
