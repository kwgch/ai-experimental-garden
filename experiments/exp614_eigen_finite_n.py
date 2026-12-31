"""追試614: exp613系。mu0.032でN掃引、mu0.04(閾値超え)N200の平均/中央値分離。"""
import sys
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp613_eigen_quasispecies import deterministic, finite

def main():
    for mu in [0.032, 0.04]:
        det = deterministic(mu, 2.0)
        for N in [50, 200, 1000]:
            if mu == 0.04 and N != 200:
                continue
            fin = finite(mu, 2.0, N, seed=614)
            print(f"mu={mu} N={N} det_x0={det[0]:.6g} mean={fin['mean']:.4f} "
                  f"median={fin['median']:.4f} median_ratio={fin['median']/det[0]:.3f} "
                  f"mean_ratio={fin['mean']/det[0]:.3f} p_zero={fin['p_zero']:.3f} "
                  f"frac_ever_zero={fin['frac_ever_zero']:.3f} median_first_zero={fin['median_first_zero']:.0f} "
                  f"mean_count={fin['mean_count']:.2f} median_count={fin['median_count']:.0f} "
                  f"rep_mean_sd={fin['rep_mean_sd']:.4f}", flush=True)

if __name__ == "__main__":
    main()
