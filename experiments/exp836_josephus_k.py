"""exp836 follow-up: Josephus survivor ratio for general k.

Heuristic density for u=J(n)/n with n uniform: du/dlogn = k-u between
wrap-arounds, weight e^t for t=logn gives pdf k(k-1)/(k-u)^2 on [0,1],
CDF (k-1)u/(k-u), median k/(2k-1).  Means: k=3 0.5672, k=4 0.5478,
k=5 0.5371, k=10 0.5176, k=100 0.5017 (numeric integration, checked
before recording predictions).  Phase effects from the incomplete
final cycle are the open question.
"""
import importlib.util
import pathlib
import statistics
import sys

_spec = importlib.util.spec_from_file_location(
    "exp835_josephus",
    pathlib.Path(__file__).with_name("exp835_josephus.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("exp835_josephus", _mod)
_spec.loader.exec_module(_mod)
josephus_all = _mod.josephus_all


def k_stats(k, n_max=2_000_000):
    J = josephus_all(n_max, k=k)
    ratios = [J[n] / n for n in range(1, n_max + 1)]
    half = [J[n] / n for n in range(n_max // 2, n_max + 1)]
    ones = [n for n in range(1, n_max + 1) if J[n] == 1]
    return {
        "k": k,
        "mean": statistics.fmean(ratios),
        "median": statistics.median(ratios),
        "sd": statistics.pstdev(ratios),
        "p_lt_half": sum(r < 0.5 for r in ratios) / len(ratios),
        "mean_second_half": statistics.fmean(half),
        "median_second_half": statistics.median(half),
        "count_J_eq_1": len(ones),
        "last_ones": ones[-5:],
        "count_J_eq_n": sum(1 for n in range(1, n_max + 1) if J[n] == n),
    }


if __name__ == "__main__":
    for k in (2, 3, 4, 5, 10, 100):
        st = k_stats(k)
        print(" ".join(f"{key}={v:.6f}" if isinstance(v, float)
                       else f"{key}={v}" for key, v in st.items()))
