"""exp339: Collatz total stopping time distribution, n<=N exact enumeration."""
import sys, statistics as st

def step(n):
    return n // 2 if n % 2 == 0 else 3 * n + 1

def total_steps_bruteforce(n):
    c = 0
    while n != 1:
        n = step(n); c += 1
    return c

def terras(n):
    if n == 1:
        return 0
    x, c = n, 0
    while True:
        x = step(x); c += 1
        if x < n:
            return c

def compute(N):
    steps = [-1] * (N + 1)
    peak = [0] * (N + 1)
    steps[1] = 0; peak[1] = 1
    extra_steps = {1: 0}
    extra_peak = {1: 1}
    for n in range(2, N + 1):
        if steps[n] >= 0:
            continue
        path = []
        x = n
        while True:
            if x <= N and steps[x] >= 0:
                base_s, base_p = steps[x], peak[x]
                break
            if x > N and x in extra_steps:
                base_s, base_p = extra_steps[x], extra_peak[x]
                break
            path.append(x)
            x = step(x)
        s, p = base_s, base_p
        for v in reversed(path):
            s += 1
            if v > p:
                p = v
            if v <= N:
                steps[v] = s; peak[v] = p
            else:
                extra_steps[v] = s; extra_peak[v] = p
    return steps, peak

def q(sorted_vals, frac):
    return sorted_vals[min(len(sorted_vals) - 1, int(frac * len(sorted_vals)))]

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    N = max(1000, int(1_000_000 * scale))
    steps, peak = compute(N)
    vals = steps[1:N + 1]
    sv = sorted(vals)
    ratios = sorted(peak[n] / n for n in range(1, N + 1))
    terr = [terras(n) for n in range(1, N + 1)]
    print(f"N={N}")
    print(f"steps mean={st.fmean(vals):.4f} median={st.median(vals)} sd={st.pstdev(vals):.3f} q90={q(sv,0.90)} q99={q(sv,0.99)} max={sv[-1]} argmax={vals.index(sv[-1])+1}")
    print(f"mean-median={st.fmean(vals)-st.median(vals):.4f} frac>200={sum(v>200 for v in vals)/N:.5f}")
    for m in (1000, 10000, 100000, N):
        if m <= N:
            print(f"mean_upto_{m}={st.fmean(steps[1:m+1]):.4f} max_upto={max(steps[1:m+1])}")
    if N >= 1000000:
        print(f"ratio_mean_1e6_1e3={st.fmean(steps[1:1000001])/st.fmean(steps[1:1001]):.4f}")
    odd = [steps[n] for n in range(1, N + 1, 2)]
    print(f"odd_mean={st.fmean(odd):.4f} odd_minus_all={st.fmean(odd)-st.fmean(vals):.4f}")
    print(f"peak_ratio median={st.median(ratios):.4f} mean={st.fmean(ratios):.3f} q99={q(ratios,0.99):.3f} max={ratios[-1]:.2f}")
    print(f"terras mean={st.fmean(terr):.4f} median={st.median(terr)} max={max(terr)} frac>50={sum(v>50 for v in terr)/N:.5f} frac>20={sum(v>20 for v in terr)/N:.5f}")

if __name__ == "__main__":
    main()
