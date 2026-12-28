"""exp329: PCA spiked covariance / BBP transition.
d=200, n=400 (c=0.5). Spike l in {0,0.5,1,2,5}.
Theory: bulk edge (1+sqrt(c))^2=2.914; threshold l>sqrt(c)=0.707;
eigenvalue (1+l)(1+c/l); cos^2=(1-c/l^2)/(1+c/l).
Alternative: eigenvalue=1+l and alignment grows proportionally (no threshold).
Robustness: Student-t3 noise (var normalized), c=2 (n=100).
Center check: d, n, c, l explicit; mean/median/sd/SE separated
(cos^2 bounded, eigenvalue light tail at these sizes).
"""
import math, sys
import numpy as np

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 329
rng = np.random.default_rng(SEED)

def run(d, n, l, reps, dist="gauss"):
    evals, cos2 = [], []
    v = np.zeros(d); v[0] = 1.0
    for _ in range(reps):
        if dist == "gauss":
            X = rng.standard_normal((n, d))
        else:  # t3 scaled to unit variance: var = 3/(3-2)=3
            X = rng.standard_t(3, (n, d)) / math.sqrt(3.0)
        if l > 0:
            X[:, 0] *= math.sqrt(1.0 + l)
        S = X.T @ X / n
        w, V = np.linalg.eigh(S)
        evals.append(w[-1]); cos2.append(V[0, -1] ** 2)
    return np.array(evals), np.array(cos2)

def summ(name, a):
    print(f"{name} mean={a.mean():.5f} median={np.median(a):.5f} "
          f"sd={a.std(ddof=1):.5f} SE={a.std(ddof=1)/math.sqrt(len(a)):.5f}")

def main():
    d, n = 200, 400
    c = d / n
    reps = max(10, int(200 * SCALE))
    print(f"d={d} n={n} c={c} reps={reps} seed={SEED} "
          f"edge={(1+math.sqrt(c))**2:.4f} thresh={math.sqrt(c):.4f}")
    base = None
    for l in [0.0, 0.5, 1.0, 2.0, 5.0]:
        ev, cs = run(d, n, l, reps)
        if l == 0: base = ev.mean()
        theory_ev = (1 + l) * (1 + c / l) if l > math.sqrt(c) else (1 + math.sqrt(c)) ** 2
        theory_cs = (1 - c / l**2) / (1 + c / l) if l > math.sqrt(c) else 0.0
        print(f"l={l} theory_ev={theory_ev:.4f} theory_cos2={theory_cs:.4f} "
              f"ev_ratio_to_l0={ev.mean()/base:.4f} naive_1plusl={1+l}")
        summ(f"  ev l={l}", ev); summ(f"  cos2 l={l}", cs)
    # robustness t3
    ev, cs = run(d, n, 2.0, reps, dist="t3")
    print("t3 l=2 (gauss theory ev=3.75 cos2=0.70)")
    summ("  ev t3", ev); summ("  cos2 t3", cs)
    # robustness c=2
    ev, cs = run(200, 100, 2.0, reps)
    print("c=2 n=100 l=2 theory_ev=6.0 theory_cos2=0.25 edge=5.828")
    summ("  ev c2", ev); summ("  cos2 c2", cs)
    # known-solution check: huge spike recovers direction
    ev, cs = run(50, 500, 100.0, 20)
    print(f"check huge spike cos2 mean={cs.mean():.5f} (expect >0.99)")

if __name__ == "__main__":
    main()
