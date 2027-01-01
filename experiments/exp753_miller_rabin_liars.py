"""exp753: Miller-Rabin strong-liar fraction for random odd composites.

Rabin's bound says at most 1/4 of bases are strong liars for an odd
composite.  What does the typical composite look like?  Sample odd
composites in [1e5, 1e6), estimate each one's strong-liar and Fermat-liar
fraction from 256 uniform bases in [1, n-1], and look at the distribution
(mean vs median, tail, E[f^4]).  Alternative mechanism: every composite
sits at the 1/4 bound.  Robustness: Carmichael numbers <= 2e5 (Korselt),
where Fermat liars are all coprime bases, counted exactly over all bases.
"""
import math
import random
import statistics

DET_BASES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]


def is_prime(n):
    if n < 2:
        return False
    for p in DET_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in DET_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def is_strong_liar(a, n):
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x in (1, n - 1):
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def is_fermat_liar(a, n):
    return pow(a, n - 1, n) == 1


def spf_sieve(limit):
    spf = list(range(limit + 1))
    for i in range(2, int(limit ** 0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, limit + 1, i):
                if spf[j] == j:
                    spf[j] = i
    return spf


def factorize(n, spf):
    fac = {}
    while n > 1:
        p = spf[n]
        fac[p] = fac.get(p, 0) + 1
        n //= p
    return fac


def carmichaels(limit):
    spf = spf_sieve(limit)
    out = []
    for n in range(3, limit + 1, 2):
        if spf[n] == n:
            continue
        fac = factorize(n, spf)
        if any(e > 1 for e in fac.values()):
            continue
        if all((n - 1) % (p - 1) == 0 for p in fac):
            out.append(n)
    return out


def exact_liar_fractions(n):
    strong = sum(1 for a in range(1, n) if is_strong_liar(a, n))
    fermat = sum(1 for a in range(1, n) if is_fermat_liar(a, n))
    return strong / (n - 1), fermat / (n - 1)


def sample_composites(rng, lo, hi, count):
    out = []
    while len(out) < count:
        n = rng.randrange(lo | 1, hi, 2)
        if not is_prime(n):
            out.append(n)
    return out


def small_primes(limit=1000):
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, limit + 1, i):
                sieve[j] = False
    return [i for i, v in enumerate(sieve) if v]


def smallest_prime_factor(n, primes):
    for p in primes:
        if p * p > n:
            return n
        if n % p == 0:
            return p
    return n


def main():
    rng = random.Random(753001)
    composites = sample_composites(rng, 100_000, 1_000_000, 3000)
    primes = small_primes()
    K = 256
    strong_f, fermat_f, spfs = [], [], []
    for n in composites:
        sc = fc = 0
        for _ in range(K):
            a = rng.randrange(1, n)
            if is_strong_liar(a, n):
                sc += 1
            if is_fermat_liar(a, n):
                fc += 1
        strong_f.append(sc / K)
        fermat_f.append(fc / K)
        spfs.append(smallest_prime_factor(n, primes))

    def summ(name, xs):
        xs_sorted = sorted(xs)
        mean = statistics.fmean(xs)
        se = statistics.pstdev(xs) / math.sqrt(len(xs))
        print(f"{name}: mean={mean:.6f} (SE {se:.6f}) median={statistics.median(xs):.6f} "
              f"p90={xs_sorted[int(0.9 * len(xs))]:.6f} max={max(xs):.6f}")
        return mean

    ms = summ("strong", strong_f)
    mf = summ("fermat", fermat_f)
    print(f"fermat/strong mean ratio={mf / ms:.3f}")
    print(f"P(strong_hat=0)={sum(1 for f in strong_f if f == 0) / len(strong_f):.4f}")
    print(f"E[f^4]={statistics.fmean([f ** 4 for f in strong_f]):.3e} "
          f"vs bound (1/4)^4={0.25 ** 4:.3e}")
    print(f"P(strong_hat>=0.1)={sum(1 for f in strong_f if f >= 0.1) / len(strong_f):.4f}")
    for label, sel in [("spf<=7", [f for f, s in zip(strong_f, spfs) if s <= 7]),
                       ("spf>7", [f for f, s in zip(strong_f, spfs) if s > 7])]:
        print(f"{label}: count={len(sel)} strong mean={statistics.fmean(sel):.6f} "
              f"median={statistics.median(sel):.6f}")

    carms = carmichaels(200_000)
    print(f"carmichael<=200000 count={len(carms)} list={carms}")
    cs, cf = [], []
    for n in carms:
        s, f = exact_liar_fractions(n)
        cs.append(s)
        cf.append(f)
    summ("carmichael strong exact", cs)
    summ("carmichael fermat exact", cf)


if __name__ == "__main__":
    main()
