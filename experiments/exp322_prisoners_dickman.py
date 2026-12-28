"""exp322: exact prisoners success prob (DP) vs Dickman rho, inclusion terms."""
import math, sys

def exact_prob(n,k):
    f=[0.0]*(n+1); f[0]=1.0
    # prefix sums for O(n)
    pref=[0.0]*(n+1); pref[0]=1.0
    for m in range(1,n+1):
        lo=max(0,m-k)
        s=pref[m-1]-(pref[lo-1] if lo>0 else 0.0)
        f[m]=s/m
        pref[m]=pref[m-1]+f[m]
    return f[n]

def dickman(u, h=0.0001):
    """Integrate u rho'(u) = -rho(u-1), rho=1 on [0,1], RK4 with stored grid."""
    if u<=1: return 1.0
    steps=int(round((u-1)/h)); h=(u-1)/steps
    # grid from 0..u
    total=int(round(u/h)); vals=[1.0]*(total+1)
    def rho_at(x):
        if x<=1: return 1.0
        idx=x/h; i=int(math.floor(idx)); frac=idx-i
        if i>=total: return vals[total]
        return vals[i]*(1-frac)+vals[i+1]*frac
    start=int(round(1/h))
    for i in range(start,total):
        x=i*h; y=vals[i]
        def deriv(xx): return -rho_at(xx-1)/xx
        k1=deriv(x); k2=deriv(x+h/2); k3=deriv(x+h/2); k4=deriv(x+h)
        vals[i+1]=y+h*(k1+2*k2+2*k3+k4)/6
    # linear-interpolation RK4 loses relative accuracy when rho is tiny (u>=~8): report nan rather than a spurious negative
    return vals[total] if vals[total] > 0 else float('nan')

def harmonic(n): return sum(1.0/i for i in range(1,n+1))

def main(scale=1.0):
    print(f"scale={scale}")
    for k in (60,50,40,30,25,20,10):
        ex=exact_prob(100,k); u=100/k; rho=dickman(u)
        print(f"n=100 k={k} u={u:.4f} exact={ex:.8g} rho={rho:.8g} exact/rho={ex/rho:.6f} simple={1-(harmonic(100)-harmonic(k)):.6f}")
    # two-long-cycle inclusion term for k=40: sum over two disjoint cycles >k
    # P(specific pair of cycle lengths a,b>k, a+b<=100) summed: 1/(a*b) * C? 
    # Expected count term in inclusion-exclusion: sum_{a,b>k, a<b, a+b<=n} 1/(a*b) + sum_{a>k,2a<=n} 1/(2 a^2)
    for k in (40,30):
        term=0.0
        for a in range(k+1,101):
            for b in range(a+1,101-a):
                term+=1.0/(a*b)
            if 2*a<=100: term+=1.0/(2*a*a)
        simple=1-(harmonic(100)-harmonic(k))
        print(f"inclusion k={k} simple={simple:.6f} two_cycle_term={term:.6f} simple+term={simple+term:.6f} exact={exact_prob(100,k):.6f}")
    rho25=dickman(2.5); print(f"rho(2.5)={rho25:.8f} rho(10/3)={dickman(10/3):.8f} rho(5)={dickman(5):.8g}")
    for n,k in ((20,8),(50,20),(100,40),(400,160),(1000,400),(2000,800)):
        ex=exact_prob(n,k)
        print(f"u=2.5 n={n} k={k} exact={ex:.8f} exact-rho={ex-rho25:.6f} ratio={ex/rho25:.6f}")

if __name__=="__main__":
    main(float(sys.argv[1]) if len(sys.argv)>1 else 1.0)
