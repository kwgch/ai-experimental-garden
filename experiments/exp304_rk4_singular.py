#!/usr/bin/env python3
"""Exp304 follow-up: RK4/Simpson singular exponent, kink alignment, stiff cliff."""
import math, sys

def simpson(f, N):
    h = 1.0/N; s = f(0.0) + f(1.0)
    for i in range(1, N):
        s += (4 if i % 2 else 2) * f(i*h)
    return s*h/3

def slope(ns, errs):
    xs = [math.log(n) for n in ns]; ys = [math.log(e) for e in errs]
    mx = sum(xs)/len(xs); my = sum(ys)/len(ys)
    return -sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)

def rk4_stiff(h, lam=-100.0, T=1.0, nonlinear=False):
    y = 1.0; t = 0.0
    def f(t, y):
        return lam*(y-math.cos(t))-math.sin(t) if nonlinear else lam*y
    while t < T-1e-12:
        hh = min(h, T-t)
        k1=f(t,y); k2=f(t+hh/2,y+hh/2*k1); k3=f(t+hh/2,y+hh/2*k2); k4=f(t+hh,y+hh*k3)
        y += hh*(k1+2*k2+2*k3+k4)/6; t += hh
        if abs(y) > 1e12: break
    exact = math.cos(T) if nonlinear else math.exp(lam*T)
    return abs(y-exact)

def implicit_euler(h, lam=-100.0, T=1.0):
    y = 1.0; t = 0.0
    while t < T-1e-12:
        hh = min(h, T-t); y = y/(1-hh*lam); t += hh
    return abs(y-math.exp(lam*T))

def main():
    ns = [100,200,400,800,1600,3200]
    for alpha in [0.25,0.5,1.5,2.5,3.5]:
        exact = 1/(alpha+1)
        errs = [abs(simpson(lambda x,a=alpha: x**a, n)-exact) for n in ns]
        print(f"alpha={alpha}: slope={slope(ns,errs):.4f} "
              f"errs=" + ",".join(f"{e:.3e}" for e in errs))
    for c in [0.5, 1/3, 0.37]:
        exact = c*c/2 + (1-c)**2/2
        rows = [(n, abs(simpson(lambda x,c=c: abs(x-c), n)-exact)) for n in ns]
        print(f"kink c={c:.4f}: " + " ".join(f"N{n}:{e:.3e}(e/h2={e*n*n:.4f})" for n,e in rows))
    for h in [0.025,0.0278,0.0285,0.03,0.04]:
        print(f"rk4 stiff h={h}: err={rk4_stiff(h):.4e}")
    for h in [0.01,0.1]:
        print(f"implicitEuler h={h}: err={implicit_euler(h):.4e} "
              f"rk4err={rk4_stiff(h) if h<=0.025 else float('nan'):.4e}")
    for h in [0.025,0.04]:
        print(f"rk4 nonlinear stiff h={h}: err={rk4_stiff(h,nonlinear=True):.4e}")
    # kink coefficient vs relative position u in one Simpson panel [0,2]
    for u in [0,0.25,0.5,2/3,0.75,1.0,1.25,4/3,1.5,1.75,2.0]:
        exact = u*u/2 + (2-u)**2/2
        simp = (abs(u) + 4*abs(1-u) + abs(2-u))/3
        print(f"kinkpanel u={u:.4f}: coeff={simp-exact:.6f}")
    ns2 = [20,40,80,160,320]
    errs = [abs(simpson(lambda x: x**3.5, n)-1/4.5) for n in ns2]
    print(f"alpha=3.5 restricted slope={slope(ns2,errs):.4f}")

if __name__ == "__main__":
    main()
