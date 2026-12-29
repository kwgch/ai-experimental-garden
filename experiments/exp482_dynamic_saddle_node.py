#!/usr/bin/env python3
"""Follow-up: dynamic saddle-node delay r^(2/3), ghost passage delta^-1/2,
noise-rescue waiting-time mean/median (exponential check)."""
import math, random, statistics

EPS_C = 2/(3*math.sqrt(3)); XC = 2-1/math.sqrt(3)

def f(x, eps):
    return -(x-1)*(x-2)*(x-3)+eps

def ramp_delay(r, dt=0.002):
    x, t = 1.0, 0.0
    while t < 10000:
        eps = r*t
        k1=f(x,eps); k2=f(x+dt/2*k1,eps+r*dt/2); k3=f(x+dt/2*k2,eps+r*dt/2); k4=f(x+dt*k3,eps+r*dt)
        x += dt/6*(k1+2*k2+2*k3+k4); t += dt
        if x >= 2.0:
            return r*t - EPS_C
    return float('nan')

def ghost_time(delta, dt=0.002):
    eps = EPS_C+delta; x, t = XC-0.5, 0.0
    while x < XC+0.5 and t < 1000:
        k1=f(x,eps); k2=f(x+dt/2*k1,eps); k3=f(x+dt/2*k2,eps); k4=f(x+dt*k3,eps)
        x += dt/6*(k1+2*k2+2*k3+k4); t += dt
    return t

def rescue_times(omega=1500, eps=0.3, T=100.0, trials=300, seed=482, dt=0.01):
    rng=random.Random(seed); times=[]; censored=0
    for _ in range(trials):
        n=round(1.2135*omega); t=0.0; hit=None
        while t < T:
            x=n/omega
            birth=(6*x*x+6+eps)*omega; death=(x**3+11*x)*omega
            dn=(birth-death)*dt + math.sqrt((birth+death)*dt)*rng.gauss(0,1)
            n=max(0,n+dn); t+=dt
            if n/omega >= 2.0:
                hit=t; break
        if hit is None: censored+=1
        else: times.append(hit)
    return times, censored

def main():
    delays={}
    for r in (0.001,0.01,0.1):
        delays[r]=ramp_delay(r)
        print(f"ramp r={r} delay_eps={delays[r]:.4f}")
    print("delay ratio 0.01/0.001", round(delays[0.01]/delays[0.001],3),
          "exponent", round(math.log10(delays[0.01]/delays[0.001]),3))
    g01, g04 = ghost_time(0.01), ghost_time(0.04)
    print("ghost T delta0.01", round(g01,2), "delta0.04", round(g04,2), "ratio", round(g01/g04,3))
    times, cens = rescue_times()
    print(f"rescue times n={len(times)} censored={cens}/300 mean={statistics.mean(times):.2f} "
          f"median={statistics.median(times):.2f} mean/median={statistics.mean(times)/statistics.median(times):.3f}")

if __name__=="__main__":
    main()
