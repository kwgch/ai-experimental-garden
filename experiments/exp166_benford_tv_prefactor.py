"""exp166 follow-up (Uncertainty167): digit-TV prefactor TV/|phi1|^n.
Dominant Fourier term: ratio -> S(theta_n)=sum_d |Re[c_d e^{i theta_n}]|,
theta_n=n arg phi1. If arg phi1/pi irrational, ratio oscillates, not converge.
Phase average = (2/pi) sum|c_d|. Exact Fourier series as exp164.
"""
import math
import numpy as np
KMAX=4000
def coeffs():
    k=np.arange(1,KMAX+1); out={}
    for d in range(1,10):
        a,b=math.log10(d),math.log10(d+1)
        out[d]=(np.exp(-2j*np.pi*k*a)-np.exp(-2j*np.pi*k*b))/(2j*np.pi*k)
    return out
def phi(fam):
    k=np.arange(1,KMAX+1,dtype=float)
    if fam=="unif01": return math.log(10)/(math.log(10)+2j*np.pi*k)
    if fam=="unif051":
        lo=math.log10(0.5); w=-lo
        return np.exp(1j*np.pi*k*lo)*np.sin(np.pi*k*w)/(np.pi*k*w)
    if fam=="lognormal025": return np.exp(-2*np.pi**2*k**2*0.25**2).astype(complex)
    if fam=="halfdecade":  # increment U[0,0.5]
        return np.exp(1j*np.pi*k*0.5)*np.sin(np.pi*k*0.5)/(np.pi*k*0.5)
    raise ValueError(fam)
def tv_ratio(fam,n,cf):
    ph=phi(fam)**n; tv=0.0
    for d in range(1,10):
        dev=2*np.real(np.sum(cf[d]*ph)); tv+=abs(dev)
    tv*=0.5
    return tv, tv/abs(phi(fam)[0])**n
def main():
    cf=coeffs(); c1=np.array([cf[d][0] for d in range(1,10)])
    print(f"sum|c_d|={np.sum(np.abs(c1)):.4f} phase_avg={(2/math.pi)*np.sum(np.abs(c1)):.4f} S0={np.sum(np.abs(np.real(c1))):.4f}")
    for fam in ["unif01","lognormal025","unif051","halfdecade"]:
        p1=phi(fam)[0]
        print(f"{fam}: |phi1|={abs(p1):.4f} arg_deg={np.degrees(np.angle(p1)):.2f} |phi2|={abs(phi(fam)[1]):.4f}")
        for n in [1,2,3,5,6,8,10,13,20,30,40]:
            tv,r=tv_ratio(fam,n,cf); print(f"  n={n}: TV={tv:.6g} ratio={r:.4f}")
    ratios=[tv_ratio("unif01",n,cf)[1] for n in range(5,21)]
    print(f"unif01 ratio n5-20 max/min={max(ratios)/min(ratios):.4f} max={max(ratios):.4f} min={min(ratios):.4f}")
    ratios40=[tv_ratio("unif01",n,cf)[1] for n in range(5,41)]
    print(f"unif01 ratio n5-40 mean={np.mean(ratios40):.4f}")
    r6=tv_ratio("halfdecade",6,cf)[1]; r10=tv_ratio("halfdecade",10,cf)[1]
    print(f"halfdecade ratio6={r6:.6f} ratio10={r10:.6f} diff={abs(r6-r10):.3e}")
if __name__=="__main__":
    main()
