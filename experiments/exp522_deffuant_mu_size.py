#!/usr/bin/env python3
"""exp522 follow-up: Deffuant mu-invariance of final clusters vs time,
final inter-cluster gap, and finite-size consensus at eps=0.25."""
import json, statistics, random, sys
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp521_transfer_hc_deffuant import deffuant, summ

def main():
    reps = 32
    for mu in [0.5, 0.1]:
        rng = random.Random(522000 + int(mu * 100))
        rs = [deffuant(400, 0.1, mu, rng) for _ in range(reps)]
        gaps = [r["mingap"] / 0.1 for r in rs if r["mingap"] is not None]
        print(json.dumps(dict(cond=f"mu={mu} eps=0.1", clusters=summ([r["nclusters"] for r in rs]),
            t=summ([float(r["t"]) for r in rs]), mingap_over_eps=summ(gaps))), flush=True)
    for n in [100, 1000]:
        rng = random.Random(522500 + n)
        rs = [deffuant(n, 0.25, 0.5, rng) for _ in range(48)]
        print(json.dumps(dict(cond=f"N={n} eps=0.25", clusters=summ([r["nclusters"] for r in rs]),
            consensus=summ([1.0 if r["nclusters"] == 1 else 0.0 for r in rs]))), flush=True)

if __name__ == "__main__":
    main()
