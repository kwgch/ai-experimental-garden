#!/usr/bin/env python3
"""Transfer E x C: rescue threshold as saddle-node cliff in Schlögl bistable system.
f(x)=-(x-1)(x-2)(x-3)+eps. Small inflow eps rescues low state only past eps_c.
Birth-death decomposition: birth density 6x^2+6+eps, death density x^3+11x.
"""
import math, random, statistics

def f(x, eps, roots=(1.0,2.0,3.0)):
    a,b,c = roots
    return -(x-a)*(x-b)*(x-c)+eps

def integrate(x0, eps, T=400.0, dt=0.02, roots=(1.0,2.0,3.0)):
    x, t = x0, 0.0
    while t < T:
        k1=f(x,eps,roots); k2=f(x+dt/2*k1,eps,roots)
        k3=f(x+dt/2*k2,eps,roots); k4=f(x+dt*k3,eps,roots)
        x += dt/6*(k1+2*k2+2*k3+k4); t += dt
        if abs(f(x,eps,roots)) < 1e-10:
            break
    return x

def eps_c_bisect(roots=(1.0,2.0,3.0), lo=0.0, hi=2.0):
    # classify: from low root, final > midpoint root means rescued
    mid = roots[1]
    for _ in range(28):
        m=(lo+hi)/2
        if integrate(roots[0], m, T=600.0, dt=0.02, roots=roots) > mid:
            hi=m
        else:
            lo=m
    return (lo+hi)/2

def tau_relax(eps):
    xeq = integrate(1.0, eps)
    # perturb +0.01, time for deviation to fall to 1/e of initial (approx, near-linear)
    x, t, dt = xeq+0.01, 0.0, 0.002
    target = xeq + 0.01/math.e
    while x > target and t < 100:
        k1=f(x,eps); k2=f(x+dt/2*k1,eps); k3=f(x+dt/2*k2,eps); k4=f(x+dt*k3,eps)
        x += dt/6*(k1+2*k2+2*k3+k4); t += dt
    return t

def rescue_prob(omega, eps=0.3, T=50.0, trials=200, seed=481, dt=0.01):
    rng = random.Random(seed)
    rescued=0
    for _ in range(trials):
        n = round(1.2135*omega); t=0.0; hit=False
        while t < T:
            x=n/omega
            birth=(6*x*x+6+eps)*omega; death=(x**3+11*x)*omega
            # tau-leap Gaussian approximation
            dn = (birth-death)*dt + math.sqrt((birth+death)*dt)*rng.gauss(0,1)
            n = max(0, n+dn); t+=dt
            if n/omega >= 2.0:
                hit=True; break
        rescued += hit
    return rescued/trials

def main():
    print("eps=0.1 low final", round(integrate(1.0,0.1),4))
    print("eps=0.5 low final", round(integrate(1.0,0.5),4), "linear-alt ~1.25")
    print("eps_c bisect", round(eps_c_bisect(),4), "analytic", round(2/(3*math.sqrt(3)),4))
    print("eps=-0.3 high final", round(integrate(3.0,-0.3),4))
    print("eps=-0.5 high final", round(integrate(3.0,-0.5),4))
    t0, t36 = tau_relax(0.0), tau_relax(0.36)
    print("tau eps0", round(t0,3), "tau eps0.36", round(t36,3), "ratio", round(t36/t0,3))
    roots15=(0.5,2.0,3.5)
    ec15=eps_c_bisect(roots15, lo=0.0, hi=3.0)
    print("d=1.5 eps_c", round(ec15,4), "analytic", round(2*1.5**3/(3*math.sqrt(3)),4),
          "final at eps_c+0.05", round(integrate(0.5, ec15+0.05, roots=roots15),3))
    for om in (1000, 8000):
        p=rescue_prob(om)
        se=math.sqrt(p*(1-p)/200)
        print(f"noise rescue Omega={om} p={p:.3f} se={se:.3f} (eps=0.3,T=50,trials=200)")

if __name__=="__main__":
    main()
