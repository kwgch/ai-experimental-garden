#!/usr/bin/env python3
"""exp519: May-Leonard cyclic competition x'=x(1-x-a y-b z) (cyclic).
Interior s=1/(1+a+b); Jacobian eigenvalues -s*(1-(a+b)/2) +- i s*sqrt3/2*(a-b).
Stable spiral iff a+b<2; a+b>2 with a!=b -> heteroclinic cycle (min density -> 0,
integrated in log variables); a=b>1 -> single-species exclusion.
Alternative mechanism: bounded limit cycle. Robustness: immigration floor.
"""
import json, math

def simulate(a, b, T=500.0, dt=0.02, init=(0.4, 0.3, 0.2), immig=0.0, log=False, sample=0.2):
    # state is densities, or log-densities if log=True (immig must be 0 then)
    st = [math.log(v) for v in init] if log else list(init)
    def dens(s):
        return [math.exp(v) for v in s] if log else list(s)
    def deriv(s):
        x, y, z = dens(s)
        g = [1 - x - a * y - b * z, 1 - y - a * z - b * x, 1 - z - a * x - b * y]
        if log:
            return g
        return [x * g[0] + immig, y * g[1] + immig, z * g[2] + immig]
    out = [(0.0, dens(st))]
    steps = int(round(T / dt)); every = max(1, int(round(sample / dt)))
    for i in range(1, steps + 1):
        k1 = deriv(st)
        k2 = deriv([st[j] + dt / 2 * k1[j] for j in range(3)])
        k3 = deriv([st[j] + dt / 2 * k2[j] for j in range(3)])
        k4 = deriv([st[j] + dt * k3[j] for j in range(3)])
        st = [st[j] + dt / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(3)]
        if i % every == 0:
            out.append((round(i * dt, 6), dens(st)))
    return out

def dist(p, s):
    return math.sqrt(sum((v - s) ** 2 for v in p))

def main():
    res = {}
    # stable spiral a=1.2,b=0.6
    tr = simulate(1.2, 0.6, T=200)
    s = 1 / 2.8
    d0 = dist(tr[0][1], s)
    d100 = dist(min(tr, key=lambda r: abs(r[0] - 100))[1], s)
    peaks = [tr[i][0] for i in range(1, len(tr) - 1)
             if tr[i][1][0] > tr[i - 1][1][0] and tr[i][1][0] >= tr[i + 1][1][0] and tr[i][0] > 20]
    gaps = sorted(peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1))
    res["stable"] = {"s": s, "dist_ratio_100": d100 / d0,
                     "peak_gap_median": gaps[len(gaps) // 2] if gaps else None, "peaks": peaks}
    # heteroclinic a=1.8,b=0.6 in log vars
    tr = simulate(1.8, 0.6, T=500, log=True)
    win = [p for t, p in tr if 450 <= t <= 500]
    res["heteroclinic"] = {"min_density_450_500": min(min(p) for p in win),
                           "log10_min": math.log10(min(min(p) for p in win)),
                           "max_density_450_500": max(max(p) for p in win)}
    # symmetric exclusion a=b=1.2
    tr = simulate(1.2, 1.2, T=200)
    final = sorted(tr[-1][1], reverse=True)
    res["symmetric"] = {"final_sorted": final}
    # immigration robustness
    tr = simulate(1.8, 0.6, T=500, immig=0.002)
    win = [(t, p) for t, p in tr if 400 <= t <= 500]
    argmaxes = [max(range(3), key=lambda j: p[j]) for _, p in win]
    switches = sum(1 for i in range(1, len(argmaxes)) if argmaxes[i] != argmaxes[i - 1])
    res["immigration"] = {"min_density_400_500": min(min(p) for _, p in win), "switches_400_500": switches}
    # symmetric stable a=b=0.8, sign changes of x-s
    tr = simulate(0.8, 0.8, T=200)
    s2 = 1 / 2.6
    signs = [1 if p[0] > s2 else -1 for _, p in tr]
    res["sym_stable"] = {"s": s2, "sign_changes": sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1]),
                         "final": tr[-1][1]}
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
