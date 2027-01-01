#!/usr/bin/env python3
"""RWRE q-sweep (exp722, follow-up of exp721 transfer K x D).

q in {0.55, 0.6, 0.65, 0.7, 0.75}, a=0.7: kappa 0.237/0.479/0.731/1.0,
boundary q=0.7 (E rho=1, zero speed), q=0.75 ballistic v=0.050.
Same quenched hash environment as exp721, independent seeds.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp721_rwre import kappa, run, speed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walkers", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=30000)
    args = ap.parse_args()
    cps = [c for c in (300, 3000, 30000) if c <= args.steps]
    result = {}
    for i, q in enumerate((0.55, 0.6, 0.65, 0.7, 0.75)):
        name = f"q{q}"
        print(name, "kappa", round(kappa(q), 4), "v", round(speed(q), 4), flush=True)
        result[name] = {str(t): s for t, s in
                        run(args.walkers, args.steps, cps, seed=72201 + i, q=q, a=0.7).items()}
    # log-log exponent fit for q=0.6 median growth
    med = [(math.log(t), math.log(max(result["q0.6"][str(t)]["median"], 0.5)))
           for t in cps if result["q0.6"][str(t)]["median"] > 0]
    if len(med) >= 2:
        n = len(med)
        mx = sum(x for x, _ in med) / n
        my = sum(y for _, y in med) / n
        slope = sum((x - mx) * (y - my) for x, y in med) / sum((x - mx) ** 2 for x, _ in med)
        result["q0.6_median_exponent_fit"] = slope
        print("q0.6 median exponent fit", slope)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
