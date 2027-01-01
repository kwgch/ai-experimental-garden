"""exp788: cf sweep symmetry, censored-demand spiral, plug-in estimation."""
import math, random, statistics
from statistics import NormalDist
nd = NormalDist()
def phi(z): return math.exp(-z*z/2)/math.sqrt(2*math.pi)

def profit(mu, sig, q, c=4.0, p=10.0, s=0.0):
    z = (q-mu)/sig
    emin = mu - sig*(phi(z) - z*(1-nd.cdf(z)))
    leftover = sig*(phi(z) + z*nd.cdf(z))
    return p*emin + s*leftover - c*q

def main():
    for cf in [0.1, 0.3, 0.5, 0.6, 0.8, 0.9, 0.95]:
        c = 10*(1-cf); q = 100 + 30*nd.inv_cdf(cf)
        print(f"cf={cf} q*={q:.2f} profit={profit(100,30,q,c):.2f} "
              f"q100={profit(100,30,100,c):.2f} gain={profit(100,30,q,c)-profit(100,30,100,c):.2f}")
    # salvage s=2
    cf = (10-4)/(10-2); q = 100 + 30*nd.inv_cdf(cf)
    print(f"salvage2 cf={cf} q*={q:.2f} profit={profit(100,30,q,4,s=2):.2f}")
    # correlated 2-period total demand, mean200
    for rho in [0.0, 0.8]:
        sig_tot = 30*math.sqrt(2+2*rho); q = 200 + sig_tot*nd.inv_cdf(0.6)
        print(f"rho={rho} sig_tot={sig_tot:.2f} q*={q:.2f} profit={profit(200,sig_tot,q):.2f} "
              f"profit_per_period={profit(200,sig_tot,q)/2:.2f}")
    # plug-in n=30
    rng = random.Random(788)
    qs, losses, stockouts = [], [], []
    opt = profit(100, 30, 100+30*nd.inv_cdf(0.6))
    for _ in range(20000):
        sample = [rng.gauss(100, 30) for _ in range(30)]
        mu_h = statistics.mean(sample); sig_h = statistics.pstdev(sample)
        q = mu_h + sig_h*nd.inv_cdf(0.6)
        qs.append(q); losses.append(opt - profit(100, 30, q))
        stockouts.append(1 - nd.cdf((q-100)/30))
    print(f"plugin n30 q_mean={statistics.mean(qs):.2f} q_sd={statistics.pstdev(qs):.2f} "
          f"mean_loss={statistics.mean(losses):.2f} median_loss={statistics.median(losses):.2f} "
          f"stockout_mean={statistics.mean(stockouts):.3f} stockout_sd={statistics.pstdev(stockouts):.3f}")
    # censored spiral: each round observe n=200 sales min(D,q), naive mean/sd, update q
    for label, corrected in [("naive", False), ("em", True)]:
        rng = random.Random(789)
        q = 100 + 30*nd.inv_cdf(0.6); hist = [q]
        mu_h, sig_h = 100.0, 30.0
        for _ in range(20):
            sales = [min(rng.gauss(100, 30), q) for _ in range(200)]
            if not corrected:
                mu_h = statistics.mean(sales); sig_h = statistics.pstdev(sales)
            else:
                # EM for censored normal: censored at q (sales==q means D>=q)
                mu_h, sig_h = statistics.mean(sales), max(statistics.pstdev(sales), 1.0)
                for _ in range(50):
                    z = (q-mu_h)/sig_h
                    lam = phi(z)/max(1-nd.cdf(z), 1e-12)
                    cens = [x for x in sales if x >= q-1e-9]
                    unc = [x for x in sales if x < q-1e-9]
                    e_cens = mu_h + sig_h*lam
                    var_cens = sig_h**2*(1 + z*lam - lam*lam)
                    mu_new = (sum(unc) + len(cens)*e_cens)/len(sales)
                    var_new = (sum((x-mu_new)**2 for x in unc)
                               + len(cens)*(var_cens + (e_cens-mu_new)**2))/len(sales)
                    mu_h, sig_h = mu_new, math.sqrt(max(var_new, 1.0))
            q = mu_h + sig_h*nd.inv_cdf(0.6)
            hist.append(q)
        print(f"censored {label} q_path={[round(x,1) for x in hist[::5]]} q_final={q:.2f} "
              f"mu_hat={mu_h:.2f} sig_hat={sig_h:.2f} true_profit={profit(100,30,q):.2f}")

if __name__ == "__main__":
    main()
