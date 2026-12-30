"""exp599: correlated Condorcet jury. Exact sums + MC check."""
import math, random
from math import comb, exp, lgamma, sqrt, erf

def binom_majority(n, p):
    return sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(n//2+1, n+1))

def bb_pmf(n, mu, rho):
    s = (1-rho)/rho; a, b = mu*s, (1-mu)*s
    out = []
    lb = lgamma(a)+lgamma(b)-lgamma(a+b)
    for k in range(n+1):
        lp = (lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)
              + lgamma(k+a)+lgamma(n-k+b)-lgamma(n+a+b) - lb)
        out.append(exp(lp))
    return out

def bb_majority(n, mu, rho):
    return sum(bb_pmf(n, mu, rho)[n//2+1:])

def _betacf(a, b, x):
    qab, qap, qam = a+b, a+1, a-1
    c = 1.0; d = 1 - qab*x/qap
    if abs(d) < 1e-300: d = 1e-300
    d = 1/d; h = d
    for m in range(1, 300):
        m2 = 2*m
        aa = m*(b-m)*x/((qam+m2)*(a+m2))
        d = 1+aa*d
        if abs(d) < 1e-300: d = 1e-300
        c = 1+aa/c
        if abs(c) < 1e-300: c = 1e-300
        d = 1/d; h *= d*c
        aa = -(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d = 1+aa*d
        if abs(d) < 1e-300: d = 1e-300
        c = 1+aa/c
        if abs(c) < 1e-300: c = 1e-300
        d = 1/d; delta = d*c; h *= delta
        if abs(delta-1) < 1e-14: break
    return h

def beta_ceiling(mu, rho):
    # P(theta>0.5), theta~Beta(mu*s,(1-mu)*s) via incomplete beta
    s = (1-rho)/rho; a, b = mu*s, (1-mu)*s
    x = 0.5
    bt = exp(lgamma(a+b)-lgamma(a)-lgamma(b) + a*math.log(x) + b*math.log(1-x))
    if x < (a+1)/(a+b+2):
        cdf = bt*_betacf(a, b, x)/a
    else:
        cdf = 1 - bt*_betacf(b, a, 1-x)/b
    return 1 - cdf

def Phi(x): return 0.5*(1+erf(x/sqrt(2)))
def phi(x): return exp(-x*x/2)/sqrt(2*math.pi)

def gauss_copula(mu, rho_bin):
    # latent threshold t=Phi^-1(mu); solve latent r s.t. binary corr = rho_bin
    # bisection for t
    lo, hi = -3.0, 3.0
    for _ in range(80):
        mid = (lo+hi)/2
        if Phi(mid) < mu: lo = mid
        else: hi = mid
    t = (lo+hi)/2
    def joint(r):
        # P(Z1<t,Z2<t), corr r: integrate over common factor
        N = 800; tot = 0.0
        for i in range(N+1):
            z = -5 + 10*i/N
            w = 1 if i in (0, N) else (4 if i % 2 else 2)
            tot += w * phi(z) * Phi((t - sqrt(r)*z)/sqrt(1-r))**2
        return tot * (10/N) / 3
    lo, hi = 0.0, 0.95
    for _ in range(40):
        mid = (lo+hi)/2
        corr = (joint(mid) - mu*mu) / (mu*(1-mu))
        if corr < rho_bin: lo = mid
        else: hi = mid
    r = (lo+hi)/2
    # ceiling: P(cond p > .5) = P(sqrt(r) Z < t) = Phi(t/sqrt(r))
    return r, Phi(t/sqrt(r))

def main():
    mu = 0.6
    for n in (11, 51, 101, 501):
        print(f"indep n={n} acc={binom_majority(n, mu):.6f}")
    for rho in (0.01, 0.05, 0.1, 0.2):
        print(f"BB rho={rho} n101={bb_majority(101, mu, rho):.6f} "
              f"n2001={bb_majority(2001, mu, rho):.6f} ceiling={beta_ceiling(mu, rho):.6f}")
    # copy mixture, pairwise corr = c
    for c in (0.05, 0.1, 0.2):
        acc = c*mu + (1-c)*binom_majority(101, mu)
        print(f"copy c={c} n101={acc:.6f} ceiling={c*mu+(1-c):.6f}")
    r, ceil = gauss_copula(mu, 0.1)
    print(f"gauss copula binary_rho=0.1 latent_r={r:.4f} ceiling={ceil:.6f}")
    # vote share moments from exact pmf
    for rho in (0.0, 0.1):
        n = 101
        if rho == 0:
            pmf = [comb(n, k)*mu**k*(1-mu)**(n-k) for k in range(n+1)]
        else:
            pmf = bb_pmf(n, mu, rho)
        mean = sum(k/n*p for k, p in enumerate(pmf))
        var = sum((k/n-mean)**2*p for k, p in enumerate(pmf))
        cdf = 0.0; med = None
        for k, p in enumerate(pmf):
            cdf += p
            if med is None and cdf >= 0.5: med = k/n
        print(f"share rho={rho} mean={mean:.6f} sd={sqrt(var):.6f} median={med:.4f} pmf_sum={sum(pmf):.12f}")
    # MC cross-check BB rho=0.1 via theta sampling
    rng = random.Random(599)
    s = 9.0; a, b = mu*s, (1-mu)*s
    reps = 20000; hits = 0
    for _ in range(reps):
        theta = rng.betavariate(a, b)
        votes = sum(1 for _ in range(101) if rng.random() < theta)
        hits += votes > 50
    p = hits/reps
    print(f"MC BB rho=0.1 n101 acc={p:.4f} SE={sqrt(p*(1-p)/reps):.4f}")

if __name__ == "__main__":
    main()
