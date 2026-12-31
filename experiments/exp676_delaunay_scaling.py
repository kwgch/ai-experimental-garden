#!/usr/bin/env python3
"""exp676 (follow-up to exp675): Delaunay scaling in n.

Hull vertices h ~ c n^(1/3) for uniform square points; degree deficit
6-mean_deg ~ (6+2h)/n; edge length ~ const/sqrt(n); max degree grows
logarithmically; boundary/interior area ratio vs n.
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp675_delaunay import delaunay_stats  # noqa: E402

import numpy as np  # noqa: E402


def slope(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


def summarise(ns=(250, 500, 1000, 2000, 4000, 8000), seed=676):
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        reps = max(20, min(200, 40000 // n))
        rows = [delaunay_stats(rng.random((n, 2))) for _ in range(reps)]
        agg = {"reps": reps}
        for key in ("h", "mean_deg", "max_deg", "edge_mean",
                    "boundary_area_mean", "interior_area_mean", "T"):
            vals = [r[key] for r in rows]
            agg[key] = statistics.mean(vals)
            agg[key + "_se"] = statistics.pstdev(vals) / math.sqrt(reps)
            agg[key + "_median"] = statistics.median(vals)
        agg["deficit"] = 6.0 - agg["mean_deg"]
        agg["edge_mean_sqrt_n"] = agg["edge_mean"] * math.sqrt(n)
        agg["area_ratio"] = (agg["boundary_area_mean"]
                             / agg["interior_area_mean"])
        agg["T_over_n"] = agg["T"] / n
        out[str(n)] = agg
    ns_list = list(ns)
    out["h_slope"] = slope([math.log(n) for n in ns_list],
                           [math.log(out[str(n)]["h"]) for n in ns_list])
    scaled = [out[str(n)]["edge_mean_sqrt_n"] for n in ns_list]
    out["edge_scaled_max_min"] = max(scaled) / min(scaled)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summarise(), indent=1, sort_keys=True, default=str))
