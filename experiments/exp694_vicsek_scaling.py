"""exp694: Vicsek follow-up - eta_c, susceptibility N-dependence,
band density variance, ordering time. Reuses exp693 core."""
import math
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp693_vicsek import run


def sweep_phis(reps, **kw):
    return [run(seed=2000 + r, **kw)["phi"] for r in range(reps)]


def main():
    # fine eta sweep, N=400
    print("fine sweep N400 reps12", flush=True)
    prev = None
    eta_c = None
    for k in range(13):
        eta = 0.25 * k
        phis = sweep_phis(12, eta=eta)
        mean = statistics.mean(phis)
        chi = 400 * statistics.pvariance(phis)
        print(f"eta={eta:.2f} phi={mean:.4f} median={statistics.median(phis):.4f} "
              f"chi={chi:.2f}", flush=True)
        if prev is not None and prev[1] >= 0.5 > mean and eta_c is None:
            eta0, phi0 = prev
            eta_c = eta0 + 0.25 * (phi0 - 0.5) / (phi0 - mean)
        prev = (eta, mean)
    print(f"eta_c(phi=0.5)={eta_c}", flush=True)

    # susceptibility vs N at etas near transition
    for n, L, reps, steps, burn in ((100, 10.0, 24, 500, 300),
                                    (1600, 40.0, 6, 400, 250)):
        chi_max = 0.0
        for eta in (1.25, 1.5, 1.75, 2.0, 2.25):
            phis = sweep_phis(reps, n=n, L=L, eta=eta, steps=steps, burn=burn)
            chi = n * statistics.pvariance(phis)
            chi_max = max(chi_max, chi)
            print(f"N={n} eta={eta} phi={statistics.mean(phis):.4f} "
                  f"median={statistics.median(phis):.4f} chi={chi:.2f}",
                  flush=True)
        print(f"N={n} chi_max={chi_max:.2f}", flush=True)

    # band density variance
    for eta in (1.75, 3.0, 0.5):
        bvs = [run(seed=3000 + r, eta=eta)["block_var"] for r in range(12)]
        print(f"block_var eta={eta} mean={statistics.mean(bvs):.2f} "
              f"median={statistics.median(bvs):.2f}", flush=True)

    # ordering time at eta=0.5
    times = []
    for r in range(24):
        res = run(seed=4000 + r, eta=0.5, steps=1000, burn=1000,
                  record_first_above=0.8)
        times.append(res["first_above"])
    done = [t for t in times if t is not None]
    print(f"order_time eta0.5: reached={len(done)}/24 "
          f"median={statistics.median(done) if done else None} "
          f"mean={statistics.mean(done) if done else None} "
          f"min={min(done) if done else None} max={max(done) if done else None}",
          flush=True)


if __name__ == "__main__":
    main()
