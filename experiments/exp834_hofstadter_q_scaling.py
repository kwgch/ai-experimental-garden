"""exp834 follow-up: dyadic scaling of Hofstadter Q fluctuations.

Blocks (2^k, 2^{k+1}] for k=10..19; fit log sd(eps) vs log block
geometric centre.  Linearised prediction beta=log2(3)/2=0.792.
"""
import math
import statistics

import importlib.util
import pathlib
import sys

_spec = importlib.util.spec_from_file_location(
    "exp833_hofstadter_q",
    pathlib.Path(__file__).with_name("exp833_hofstadter_q.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("exp833_hofstadter_q", _mod)
_spec.loader.exec_module(_mod)
block_stats = _mod.block_stats
q_sequence = _mod.q_sequence


def scaling(k_lo=10, k_hi=19):
    n_max = 2 ** (k_hi + 1)
    q = q_sequence(n_max)
    blocks = []
    for k in range(k_lo, k_hi + 1):
        lo, hi = 2 ** k, 2 ** (k + 1)
        st = block_stats(q, lo, hi)
        st["k"] = k
        st["centre"] = math.sqrt(lo * hi)
        blocks.append(st)
    xs = [math.log(b["centre"]) for b in blocks]
    ys = [math.log(b["sd_eps"]) for b in blocks]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    beta = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))
    # local slopes between consecutive blocks
    local = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
             for i in range(len(xs) - 1)]
    return {"blocks": blocks, "beta": beta, "local_slopes": local,
            "last_ratio": blocks[-1]["sd_eps"] / blocks[-2]["sd_eps"]}


if __name__ == "__main__":
    r = scaling()
    for b in r["blocks"]:
        print(f"k={b['k']} ({b['lo']},{b['hi']}] mean_ratio="
              f"{b['mean_ratio']:.6f} median_ratio={b['median_ratio']:.6f} "
              f"sd_eps={b['sd_eps']:.3f} rho1={b['rho1']:.4f} "
              f"frac_pos={b['frac_pos']:.4f} max/sd={b['max_over_sd']:.3f} "
              f"skew={b['skew']:.3f} kurt={b['excess_kurt']:.3f} "
              f"frac_far={b['frac_far']:.6f}")
    print("local_slopes=" + " ".join(f"{s:.3f}" for s in r["local_slopes"]))
    print(f"beta_fit={r['beta']:.4f} last_sd_ratio={r['last_ratio']:.4f} "
          f"beta_linearised={math.log2(3)/2:.4f}")
