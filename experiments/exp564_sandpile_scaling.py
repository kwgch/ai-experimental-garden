"""exp564 (follow-up of exp563): sandpile scaling in L.

Mean avalanche = mean(u) ~ c L^2 exactly; fixed quantiles q99 should barely
grow with L (cutoff only enters extreme quantiles); mean height rises to
17/8 from below as boundary layer shrinks.
"""
import argparse, math, statistics, time
import importlib.util, pathlib

spec = importlib.util.spec_from_file_location(
    "exp563", pathlib.Path(__file__).with_name("exp563_sandpile.py"))
exp563 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp563)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    plan = [(16, 400000), (24, 300000), (32, 250000), (48, 200000), (64, 150000)]
    if args.smoke:
        plan = [(16, 3000), (32, 2000)]
    results = {}
    for L, n_meas in plan:
        u = exp563.exact_u(L)
        umean = sum(sum(r) for r in u) / (L * L)
        n_burn = 10 * L * L
        sp, sizes, areas, h_mid = exp563.simulate(L, n_burn, n_meas, seed=564000 + L)
        ss = sorted(sizes)
        mean_s = statistics.mean(sizes)
        hmean = sum(sp.h) / (L * L)
        results[L] = dict(mean_s=mean_s, q99=exp563.quantile(ss, 0.99),
                          q999=exp563.quantile(ss, 0.999), hmean=hmean)
        print(f"L={L} n={n_meas} mean_s={mean_s:.2f} exact={umean:.2f} "
              f"ratio={mean_s/umean:.4f} mean/L2={mean_s/L**2:.6f} exact/L2={umean/L**2:.6f} "
              f"se={statistics.pstdev(sizes)/math.sqrt(n_meas):.2f}", flush=True)
        print(f"  median={statistics.median(sizes)} q90={exp563.quantile(ss,0.90)} "
              f"q99={results[L]['q99']} q999={results[L]['q999']} max={ss[-1]} "
              f"hmean={hmean:.4f} h_mid={h_mid:.4f}", flush=True)
    if 32 in results and 64 in results:
        r = results
        print(f"ratios L64/L32: mean={r[64]['mean_s']/r[32]['mean_s']:.3f} "
              f"q99={r[64]['q99']/max(1,r[32]['q99']):.3f} "
              f"q999={r[64]['q999']/max(1,r[32]['q999']):.3f}", flush=True)
    print(f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
