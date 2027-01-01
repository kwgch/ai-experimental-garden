"""exp787: newsvendor - flat optimum, mean/median profit split, distribution shape."""
import math, random, statistics
from statistics import NormalDist
nd = NormalDist()
def phi(z): return math.exp(-z*z/2)/math.sqrt(2*math.pi)

def normal_stats(mu, sig, q, p=10.0, c=4.0, s=0.0):
    z = (q-mu)/sig
    emin = mu - sig*(phi(z) - z*(1-nd.cdf(z)))
    leftover = sig*(phi(z) + z*nd.cdf(z))
    shortage = sig*(phi(z) - z*(1-nd.cdf(z)))
    profit = p*emin + s*leftover - c*q
    median_profit = p*min(mu, q) + s*max(q-mu, 0) - c*q
    return dict(q=q, emin=emin, leftover=leftover, shortage=shortage,
                profit=profit, median_profit=median_profit, stockout=1-nd.cdf(z))

def q_opt(mu, sig, p=10.0, c=4.0, s=0.0):
    cf = (p-c)/(p-s)
    return mu + sig*nd.inv_cdf(cf), cf

def numeric_opt(pdf_cdf, p=10.0, c=4.0):
    # grid search expected profit via numeric integration of E[min(D,q)]
    best = None
    q = 40.0
    while q <= 200.0:
        emin = integrate_emin(pdf_cdf, q)
        pr = p*emin - c*q
        if best is None or pr > best[1]: best = (q, pr, emin)
        q += 0.25
    return best

def integrate_emin(dist, q):
    # E[min(D,q)] = integral_0^q P(D>t) dt  (D>=0 approx; normal handled analytically elsewhere)
    cdf = dist
    N = 4000; h = q/N; tot = 0.0
    for i in range(N+1):
        t = i*h; w = 1 if i in (0, N) else (4 if i % 2 else 2)
        tot += w*(1-cdf(t))
    return tot*h/3

def main():
    for sig, c in [(30, 4), (60, 4), (30, 1)]:
        q, cf = q_opt(100, sig, c=c)
        st = normal_stats(100, sig, q, c=c)
        st100 = normal_stats(100, sig, 100, c=c)
        print(f"normal sig={sig} c={c} cf={cf:.2f} q*={q:.2f} profit={st['profit']:.2f} "
              f"median_profit={st['median_profit']:.2f} q100_profit={st100['profit']:.2f} "
              f"oracle={(10-c)*100:.0f} stockout={st['stockout']:.3f} "
              f"leftover={st['leftover']:.2f} shortage={st['shortage']:.2f} emin={st['emin']:.2f}")
    # lognormal mean100 var900
    sl = math.sqrt(math.log(1+0.09)); ml = math.log(100)-sl*sl/2
    ln_cdf = lambda t: nd.cdf((math.log(t)-ml)/sl) if t > 0 else 0.0
    q, pr, emin = numeric_opt(ln_cdf)
    print(f"lognormal q*={q:.2f} profit={pr:.2f} emin={emin:.2f} median_demand={math.exp(ml):.2f} "
          f"analytic_q60={math.exp(ml+sl*nd.inv_cdf(0.6)):.2f}")
    # uniform mean100 var900
    h = 30*math.sqrt(3); a, b = 100-h, 100+h
    un_cdf = lambda t: min(max((t-a)/(b-a), 0.0), 1.0)
    q, pr, emin = numeric_opt(un_cdf)
    print(f"uniform q*={q:.2f} profit={pr:.2f} emin={emin:.2f} analytic_q60={a+0.6*(b-a):.2f}")
    # sim check normal sig30 q*
    rng = random.Random(787)
    q, _ = q_opt(100, 30)
    profits = []
    for _ in range(200000):
        d = rng.gauss(100, 30)
        profits.append(10*min(d, q) - 4*q)
    profits.sort()
    print(f"sim normal mean_profit={statistics.mean(profits):.2f} "
          f"se={statistics.pstdev(profits)/math.sqrt(len(profits)):.2f} "
          f"median_profit={profits[len(profits)//2]:.2f} sd={statistics.pstdev(profits):.2f} "
          f"p10={profits[len(profits)//10]:.2f} frac_loss={sum(1 for x in profits if x<0)/len(profits):.4f}")

if __name__ == "__main__":
    main()
