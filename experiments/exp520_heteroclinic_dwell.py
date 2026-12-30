#!/usr/bin/env python3
"""exp520 (follow-up): heteroclinic dwell-time ratios in May-Leonard.
At single-species saddle, invader grows at 1-b, loser decays at a-1;
dwell ratio -> (a-1)/(1-b). Stable spiral (a+b<2): dwell ~ period/3, ratio ~1.
Log-density RK4 via exp519.simulate.
"""
import json, math, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp519_may_leonard import simulate

def dwells(tr):
    """Intervals between argmax switches (sampled series)."""
    switches = []
    prev = max(range(3), key=lambda j: tr[0][1][j])
    for t, p in tr[1:]:
        cur = max(range(3), key=lambda j: p[j])
        if cur != prev:
            switches.append(t); prev = cur
    return [switches[i + 1] - switches[i] for i in range(len(switches) - 1)], switches

def case(a, b, T):
    tr = simulate(a, b, T=T, dt=0.05, log=True, sample=0.25)
    dw, sw = dwells(tr)
    ratios = [dw[i + 1] / dw[i] for i in range(len(dw) - 1) if dw[i] > 0]
    late = ratios[len(ratios) // 2:] if len(ratios) >= 4 else ratios
    return {"a": a, "b": b, "predicted_ratio": (a - 1) / (1 - b) if b < 1 else None,
            "n_switches": len(sw), "dwells": [round(d, 2) for d in dw],
            "ratios": [round(r, 3) for r in ratios],
            "late_ratio_median": statistics.median(late) if late else None,
            "dwell_median_late": statistics.median(dw[len(dw) // 2:]) if dw else None}

def main():
    res = [case(1.8, 0.6, 2000), case(1.5, 0.7, 3000), case(1.8, 0.8, 4000), case(1.2, 0.6, 500)]
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
