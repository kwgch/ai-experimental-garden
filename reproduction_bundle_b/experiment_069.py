#!/usr/bin/env python3

import math
import time


N = 50_000_000


def sieve(n):
    """Odd-number sieve.  The byte at index k represents odd 2*k+1."""
    size = n // 2 + 1
    sieve = bytearray(b"\x01") * size
    sieve[0] = 0
    limit = math.isqrt(n)
    for p in range(3, limit + 1, 2):
        k = p >> 1
        if sieve[k]:
            start = (p * p) >> 1
            sieve[start:size:p] = b"\x00" * (((size - 1 - start) // p) + 1)
    return sieve


def is_prime(sieve, n):
    if n == 2:
        return True
    if n < 2 or n % 2 == 0:
        return False
    return sieve[n >> 1] != 0


def main():
    started = time.perf_counter()
    s = sieve(N)

    pi_n = 1 + sum(s[1:N // 2])  # 2 plus the odd primes

    d4 = 0
    d3 = 0
    first_negative = None
    prev = 2
    prev_10m = 2
    max_gap = 0
    max_gap_p = None
    max_gap_q = None
    max_gap_10m = 0
    max_gap_p_10m = None
    max_gap_q_10m = None
    twin_count = 0

    for k in range(1, N // 2):
        p = (k << 1) + 1
        if not s[k]:
            continue

        if p % 4 == 1:
            d4 -= 1
        else:
            d4 += 1
        if p != 3:
            if p % 3 == 2:
                d3 += 1
            elif p % 3 == 1:
                d3 -= 1

        if d4 < 0 and first_negative is None:
            first_negative = p

        gap = p - prev
        if gap > max_gap:
            max_gap = gap
            max_gap_p = prev
            max_gap_q = p
        if p <= 10_000_000:
            gap_10m = p - prev_10m
            if gap_10m > max_gap_10m:
                max_gap_10m = gap_10m
                max_gap_p_10m = prev_10m
                max_gap_q_10m = p
            prev_10m = p
        prev = p

        if p + 2 <= N and s[(p + 2) >> 1]:
            twin_count += 1

    # Include p = 2 in D3: 2 is 2 mod 3.
    d3 += 1

    positive = 0
    negative = 0
    zero = 0
    d4_running = 0
    for x in range(1000, N + 1):
        if x == 1000:
            # d4_running is evaluated by summing p <= x, including p=2 (which contributes 0).
            for k in range(1, 1000 // 2):
                p = (k << 1) + 1
                if s[k]:
                    d4_running += 1 if p % 4 == 3 else -1
            # 2 mod 4 is not in D4 and contributes zero.
        elif is_prime(s, x):
            d4_running += 1 if x % 4 == 3 else -1

        if d4_running > 0:
            positive += 1
        elif d4_running < 0:
            negative += 1
        else:
            zero += 1

    ln_n = math.log(N)
    ln_10m = math.log(10_000_000)
    sqrt_n = math.sqrt(N)
    sqrt_pi_n = math.sqrt(pi_n)

    c2 = 0.6601618158468695735
    hl_point = 2.0 * c2 * N / (ln_n * ln_n)
    hl_ratio = twin_count / hl_point

    occupancy_length = positive + negative + zero
    if occupancy_length != N - 1000 + 1:
        raise AssertionError("occupancy length mismatch")

    print("N=50000000")
    print("pi(N)=%d" % pi_n)
    print("pi(N)/(N/ln N)=%.12f" % (pi_n / (N / ln_n)))
    print("D4(3_mod_4_minus_1_mod_4)=%d" % d4)
    print("sqrt(N)/ln N=%.12f" % (sqrt_n / ln_n))
    print("sqrt(pi(N))=%.12f" % sqrt_pi_n)
    print("D3(2_mod_3_minus_1_mod_3)=%d" % d3)
    print("D4_sign_occupancy[1000,N]_positive_fraction=%.12f" % (positive / occupancy_length))
    print("D4_sign_occupancy[1000,N]_negative_fraction=%.12f" % (negative / occupancy_length))
    print("D4_sign_occupancy[1000,N]_zero_fraction=%.12f" % (zero / occupancy_length))
    print("D4_sign_occupancy_length=%d" % occupancy_length)
    print("first_prime_with_D4_negative=%s" % (str(first_negative) if first_negative is not None else "none"))
    print("max_prime_gap_le_N=%d" % max_gap)
    print("gap_lower_prime=%d" % max_gap_p)
    print("gap_upper_prime=%d" % max_gap_q)
    print("max_gap/(ln N)^2=%.12f" % (max_gap / (ln_n * ln_n)))
    print("max_prime_gap_le_10m=%d" % max_gap_10m)
    print("gap_lower_prime_le_10m=%d" % max_gap_p_10m)
    print("gap_upper_prime_le_10m=%d" % max_gap_q_10m)
    print("max_gap_10m/(ln 10m)^2=%.12f" % (max_gap_10m / (ln_10m * ln_10m)))
    print("twin_prime_count_le_N=%d" % twin_count)
    print("hardy_littlewood_constant=%.15f" % c2)
    print("hardy_littlewood_point_formula=2*C2*N/(ln N)^2")
    print("hardy_littlewood_point_prediction=%.12f" % hl_point)
    print("twin_count/point_prediction=%.12f" % hl_ratio)
    print("interpretation_D4=number_of_primes_3_mod_4_minus_number_1_mod_4")
    print("interpretation_D3=2_is_plus,_primes_1_mod_3_minus,_primes_2_mod_3_plus;_3_excluded")
    print("interpretation_sign_right_continuous=equally spaced integer x; update at each prime")
    print("tie_handling=max_gap_uses_first_occurrence")
    print("elapsed_seconds=%.3f" % (time.perf_counter() - started))


if __name__ == "__main__":
    main()
