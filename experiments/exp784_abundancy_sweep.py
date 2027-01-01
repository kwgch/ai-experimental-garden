"""exp784 (follow-up to exp783): abundancy stratified by v2, omega, squarefree;
threshold sweep, N-convergence of the abundant fraction, perfect/amicable counts.
"""
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp783_abundancy import sieve


def stratum(sigma, members, label):
    if not members:
        print(f"{label}: empty", flush=True)
        return
    vals = [sigma[n] / n for n in members]
    print(f"{label}: count={len(members)} mean={st.fmean(vals):.4f} "
          f"median={st.median(vals):.4f} "
          f"P>2={sum(1 for v in vals if v > 2.0)/len(vals):.5f}", flush=True)


def main():
    N = 1_000_000
    sigma, omega, v2, sqfree = sieve(N)
    for e in range(0, 5):
        if e < 4:
            members = [n for n in range(1, N + 1) if v2[n] == e]
            stratum(sigma, members, f"v2={e}")
        else:
            members = [n for n in range(1, N + 1) if v2[n] >= 4]
            stratum(sigma, members, "v2>=4")
    for k in range(0, 8):
        members = [n for n in range(1, N + 1) if omega[n] == k]
        stratum(sigma, members, f"omega={k}")
    stratum(sigma, [n for n in range(1, N + 1) if sqfree[n]], "squarefree")
    stratum(sigma, [n for n in range(1, N + 1) if not sqfree[n]], "non-squarefree")
    vals = [sigma[n] / n for n in range(1, N + 1)]
    for t in (1.5, 2.0, 2.5, 3.0, 3.5):
        print(f"P(abundancy>{t})={sum(1 for v in vals if v > t)/N:.6f}", flush=True)
    geo = math.exp(st.fmean(math.log(v) for v in vals))
    print(f"geomean={geo:.5f} median={st.median(vals):.5f} mean={st.fmean(vals):.5f}",
          flush=True)
    for M in (1_000, 10_000, 100_000, 1_000_000):
        p2 = sum(1 for n in range(1, M + 1) if sigma[n] > 2 * n) / M
        print(f"N={M}: P>2={p2:.5f}", flush=True)
    perfect = [n for n in range(1, N + 1) if sigma[n] == 2 * n]
    amicable = []
    for n in range(1, N + 1):
        m = sigma[n] - n
        if n < m <= N and sigma[m] - m == n:
            amicable.append((n, m))
    print(f"perfect={perfect} amicable_pairs={len(amicable)} first={amicable[:5]}",
          flush=True)


if __name__ == "__main__":
    main()
