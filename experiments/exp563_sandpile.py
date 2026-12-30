"""exp563: Abelian sandpile (BTW) on LxL open grid.

Exact anchor: for stationary random addition, E[total topplings] = mean(u)
where -Delta u = 1 (u = row sums of Green function). Center addition gives
u(center) by symmetry. Median avalanche is 0 while mean ~0.037 L^2.
"""
import argparse, math, random, statistics, time


def exact_u(L):
    """Solve -Delta u = 1 on LxL, zero outside, via sine eigenbasis."""
    S = [sum(math.sin(math.pi * i * x / (L + 1)) for x in range(1, L + 1))
         for i in range(1, L + 1)]
    lam = [2 - 2 * math.cos(math.pi * i / (L + 1)) for i in range(1, L + 1)]
    V = [[math.sin(math.pi * i * x / (L + 1)) for i in range(1, L + 1)]
         for x in range(1, L + 1)]
    # coeff[i][j] = S_i S_j / (lam_i + lam_j); u = (2/(L+1))^2 V coeff V^T
    tmp = [[sum(V[x][i] * S[i] * S[j] / (lam[i] + lam[j]) for i in range(L))
            for j in range(L)] for x in range(L)]
    u = [[(2.0 / (L + 1)) ** 2 * sum(tmp[x][j] * V[y][j] for j in range(L))
          for y in range(L)] for x in range(L)]
    return u


class Sandpile:
    def __init__(self, L, rng):
        self.L = L
        self.h = [rng.randrange(4) for _ in range(L * L)]
        self.instack = bytearray(L * L)
        self.stamp = [0] * (L * L)
        self.cur = 0

    def add(self, site):
        """Add one grain; return (total topplings, distinct sites toppled)."""
        L, h = self.L, self.h
        h[site] += 1
        if h[site] < 4:
            return 0, 0
        self.cur += 1
        stack = [site]
        self.instack[site] = 1
        total = 0
        area = 0
        while stack:
            i = stack.pop()
            self.instack[i] = 0
            hv = h[i]
            if hv < 4:
                continue
            k = hv // 4
            h[i] = hv - 4 * k
            total += k
            if self.stamp[i] != self.cur:
                self.stamp[i] = self.cur
                area += 1
            x, y = i % L, i // L
            if x > 0:
                n = i - 1; h[n] += k
                if h[n] >= 4 and not self.instack[n]:
                    stack.append(n); self.instack[n] = 1
            if x < L - 1:
                n = i + 1; h[n] += k
                if h[n] >= 4 and not self.instack[n]:
                    stack.append(n); self.instack[n] = 1
            if y > 0:
                n = i - L; h[n] += k
                if h[n] >= 4 and not self.instack[n]:
                    stack.append(n); self.instack[n] = 1
            if y < L - 1:
                n = i + L; h[n] += k
                if h[n] >= 4 and not self.instack[n]:
                    stack.append(n); self.instack[n] = 1
        return total, area


def simulate(L, n_burn, n_meas, seed, mode="uniform"):
    rng = random.Random(seed)
    sp = Sandpile(L, rng)
    center = (L // 2) * L + L // 2
    pick = (lambda: center) if mode == "center" else (lambda: rng.randrange(L * L))
    for _ in range(n_burn):
        sp.add(pick())
    sizes, areas = [], []
    h_mid = None
    for t in range(n_meas):
        s, a = sp.add(pick())
        sizes.append(s); areas.append(a)
        if t == n_meas // 2:
            h_mid = sum(sp.h) / (L * L)
    return sp, sizes, areas, h_mid


def quantile(sorted_vals, q):
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


def tau_mle(sizes, smin):
    tail = [s for s in sizes if s >= smin]
    if len(tail) < 50:
        return float("nan"), len(tail)
    return 1 + len(tail) / sum(math.log(s / (smin - 0.5)) for s in tail), len(tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    L = 64
    u = exact_u(L)
    umean = sum(sum(r) for r in u) / (L * L)
    ucenter = u[L // 2][L // 2]
    print(f"exact L={L} mean(u)={umean:.3f} mean/L2={umean/L**2:.6f} "
          f"u(center)={ucenter:.3f} ratio={ucenter/umean:.4f}", flush=True)

    n_burn, n_meas = (2000, 3000) if args.smoke else (30000, 400000)
    sp, sizes, areas, h_mid = simulate(L, n_burn, n_meas, seed=563001)
    ss = sorted(sizes)
    mean_s = statistics.mean(sizes)
    sd_s = statistics.pstdev(sizes)
    print(f"uniform n={n_meas} mean_s={mean_s:.2f} ratio_to_exact={mean_s/umean:.4f} "
          f"sd={sd_s:.1f} se_mean={sd_s/math.sqrt(n_meas):.2f}", flush=True)
    print(f"  median={statistics.median(sizes)} p0={sum(1 for s in sizes if s==0)/n_meas:.4f} "
          f"q90={quantile(ss,0.90)} q99={quantile(ss,0.99)} q999={quantile(ss,0.999)} max={ss[-1]}", flush=True)
    print(f"  mean_area={statistics.mean(areas):.2f} median_area={statistics.median(areas)}", flush=True)
    for smin in (10, 20, 50):
        tau, ntail = tau_mle(sizes, smin)
        print(f"  tau_mle smin={smin}: tau={tau:.4f} ntail={ntail}", flush=True)
    # height distribution: overall and central half
    counts = [0, 0, 0, 0]
    for v in sp.h:
        counts[v] += 1
    print(f"  height overall mean={sum(sp.h)/(L*L):.4f} mid_meas={h_mid:.4f} "
          f"p={[round(c/(L*L),4) for c in counts]}", flush=True)
    lo, hi = L // 4, 3 * L // 4
    central = [sp.h[y * L + x] for y in range(lo, hi) for x in range(lo, hi)]
    cc = [0, 0, 0, 0]
    for v in central:
        cc[v] += 1
    print(f"  height central mean={sum(central)/len(central):.4f} "
          f"p={[round(c/len(central),4) for c in cc]}", flush=True)

    # robustness: center addition (own stationary state)
    n_burn_c, n_meas_c = (1000, 1500) if args.smoke else (20000, 80000)
    _, sizes_c, _, _ = simulate(L, n_burn_c, n_meas_c, seed=563002, mode="center")
    mean_c = statistics.mean(sizes_c)
    print(f"center n={n_meas_c} mean_s={mean_c:.2f} ratio_to_exact={mean_c/ucenter:.4f} "
          f"ratio_center_uniform={mean_c/mean_s:.4f} median={statistics.median(sizes_c)} "
          f"se={statistics.pstdev(sizes_c)/math.sqrt(n_meas_c):.2f}", flush=True)
    print(f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
