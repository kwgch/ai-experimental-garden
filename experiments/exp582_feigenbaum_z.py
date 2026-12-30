#!/usr/bin/env python3
"""exp582 (follow-up to exp581): Feigenbaum delta depends on the order z of
the maximum. f(x) = 1 - a|x|^z, critical point 0. Superstable A_n has the
critical point on a period-2^n cycle; A_1 = 1 exactly for every z
(f(0)=1, f(1)=0). D_n = (A_n-A_{n-1})/(A_{n+1}-A_n) should approach a
z-dependent delta_z (z=2: 4.669..., z=3: ~5.967, z=4: 7.284686...,
z=6: ~9.296), increasing in z. Roots by scan + bisection as in exp581.
"""
import statistics

Z_VALUES = [1.5, 2.0, 3.0, 4.0, 6.0]
A_INF_Z2 = 1.401155189


def make_f(z):
    return lambda a, x: 1.0 - a * abs(x) ** z


def F(f, a, period):
    x = 0.0
    for _ in range(period):
        x = f(a, x)
    return x


def first_root(f, period, lo, hi, grid=20001):
    lo = lo + (hi - lo) * 1e-7  # F(lo)=0 exactly; avoid residual fake bracket
    prev_q, prev_v = lo, F(f, lo, period)
    for i in range(1, grid + 1):
        q = lo + (hi - lo) * i / grid
        v = F(f, q, period)
        if v == 0.0:
            return q
        if prev_v != 0.0 and (v < 0) != (prev_v < 0):
            a_, b, fa = prev_q, q, prev_v
            for _ in range(100):
                m = 0.5 * (a_ + b)
                fm = F(f, m, period)
                if (fm < 0) == (fa < 0):
                    a_, fa = m, fm
                else:
                    b = m
            return 0.5 * (a_ + b)
        prev_q, prev_v = q, v
    raise RuntimeError(f"no root period={period} in ({lo},{hi}]")


def sequence(z, n_max=6):
    f = make_f(z)
    seq = [1.0]  # A_1, period 2, exact for all z
    gap = 0.7
    for n in range(2, n_max + 1):
        lo = seq[-1]
        r = first_root(f, 2 ** n, lo, lo + gap)
        gap = r - lo
        seq.append(r)
    return seq  # A_1..A_6


def deltas(seq):
    # D_n for n=2..5 from A_1..A_6
    return [(seq[i] - seq[i - 1]) / (seq[i + 1] - seq[i])
            for i in range(1, len(seq) - 1)]


def main():
    d5s, a_infs = {}, {}
    for z in Z_VALUES:
        seq = sequence(z)
        ds = deltas(seq)
        d5 = ds[-1]
        extrap = seq[-1] + (seq[-1] - seq[-2]) / (d5 - 1.0)
        d5s[z], a_infs[z] = d5, extrap
        print(f"z={z}: A1..A6={[round(v, 9) for v in seq]}")
        print(f"z={z}: D2..D5={[round(v, 6) for v in ds]} extrap_a_inf={extrap:.9f}")
    print(f"D5 by z: {[(z, round(d5s[z], 6)) for z in Z_VALUES]}")
    print(f"a_inf_est by z: {[(z, round(a_infs[z], 6)) for z in Z_VALUES]}")
    print(f"z=2 extrap err vs known: {a_infs[2.0] - A_INF_Z2:+.3e}")
    vals = [d5s[z] for z in Z_VALUES]
    print(f"D5 mean={statistics.mean(vals):.4f} median={statistics.median(vals):.4f}")


if __name__ == "__main__":
    main()
