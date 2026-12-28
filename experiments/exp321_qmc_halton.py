"""exp321: Halton QMC vs MC vs LHS integration. Analytic truths, shifted Halton reps."""
import math, random, statistics, sys

PRIMES=[2,3,5,7,11,13,17,19,23,29,31,37]

def radical_inverse(i, base):
    f=1.0/base; r=0.0
    while i>0:
        r+=f*(i%base); i//=base; f/=base
    return r

def halton(n,d,shift=None):
    pts=[]
    for i in range(1,n+1):
        p=[radical_inverse(i,PRIMES[j]) for j in range(d)]
        if shift: p=[(p[j]+shift[j])%1.0 for j in range(d)]
        pts.append(p)
    return pts

def mc_pts(n,d,rng): return [[rng.random() for _ in range(d)] for _ in range(n)]

def lhs_pts(n,d,rng):
    cols=[]
    for _ in range(d):
        perm=list(range(n)); rng.shuffle(perm)
        cols.append([(perm[i]+rng.random())/n for i in range(n)])
    return [[cols[j][i] for j in range(d)] for i in range(n)]

def estimate(pts,f): return sum(f(p) for p in pts)/len(pts)

def rmse_med(errors):
    return math.sqrt(sum(e*e for e in errors)/len(errors)), statistics.median(abs(e) for e in errors)

def run_case(name,f,truth,d,n,reps,seed,methods=("mc","halton","lhs")):
    rng=random.Random(seed); out={}
    for m in methods:
        errs=[]
        for _ in range(reps):
            if m=="mc": pts=mc_pts(n,d,rng)
            elif m=="lhs": pts=lhs_pts(n,d,rng)
            else: pts=halton(n,d,[rng.random() for _ in range(d)])
            errs.append(estimate(pts,f)-truth)
        r,med=rmse_med(errs); out[m]=(r,med)
        print(f"{name} d={d} N={n} reps={reps} {m}: RMSE={r:.6g} med|err|={med:.6g} bias={statistics.mean(errs):.3g}")
    if "mc" in out:
        for m in methods:
            if m!="mc": print(f"{name} ratio {m}/mc RMSE={out[m][0]/out['mc'][0]:.6g}")
    return out

def main(scale=1.0):
    n=int(4096*scale); reps=max(10,int(200*scale))
    print(f"scale={scale} N={n} reps={reps}")
    # smooth d2
    run_case("smooth_exp_xy", lambda p: math.exp(p[0]+p[1]), (math.e-1)**2, 2, n, reps, 321)
    det=estimate(halton(n,2), lambda p: math.exp(p[0]+p[1]))
    print(f"smooth_exp_xy halton_det est={det:.8f} truth={(math.e-1)**2:.8f} abs_err={abs(det-(math.e-1)**2):.6g}")
    # smooth d10 exp(mean)
    truth10=((math.exp(0.1)-1)/0.1)**10
    run_case("smooth_exp_mean_d10", lambda p: math.exp(sum(p)/len(p)), truth10, 10, n, reps, 322, ("mc","halton"))
    # discontinuous
    run_case("discont_rect", lambda p: 1.0 if (p[0]<0.3 and p[1]<0.7) else 0.0, 0.21, 2, n, reps, 323, ("mc","halton"))
    # LHS additive d5
    run_case("additive_d5", lambda p: sum(math.exp(x) for x in p)/len(p), math.e-1, 5, n, reps, 324, ("mc","lhs","halton"))
    # peaked: integral approx pi/20 * (erf terms ~1) ; exact via erf
    a=math.sqrt(20)*0.5
    truth_peak=(math.pi/20)*(math.erf(a)**2)
    run_case("peaked_gauss", lambda p: math.exp(-20*((p[0]-.5)**2+(p[1]-.5)**2)), truth_peak, 2, n, reps, 325, ("mc","halton"))
    # N scaling halton+mc smooth d2, larger N fewer reps
    n2=int(16384*scale); reps2=max(10,int(100*scale))
    run_case("smooth_exp_xy_bigN", lambda p: math.exp(p[0]+p[1]), (math.e-1)**2, 2, n2, reps2, 326, ("mc","halton"))

if __name__=="__main__":
    main(float(sys.argv[1]) if len(sys.argv)>1 else 1.0)
