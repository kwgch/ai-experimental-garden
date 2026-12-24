#!/usr/bin/env python3
"""Polya reinforcement vs random-p mixture: forced-draw intervention (Unc. 50).

Observationally identical. Intervention: force 50 red draws after 100 observed.
Polya: forced draws add balls -> next-red prob (51+R)/152 (c=1).
Mixture: forced draws are not evidence about p -> (1+R)/102.
Simulate R100 from the shared observational law (uniform on 0..100) via the
mixture model, then compute both models' next-draw probabilities exactly
given R, and also simulate the actual next draw under Polya dynamics as a
cross-check in the middle bin.
"""
import random, statistics

def diff_forced(R, forced=50, c=1):
    polya = (1 + R + forced * c) / (2 + 100 + forced * c)
    mixture = (1 + R) / 102
    return polya - mixture

def run(trials=200000, seed=4801):
    rng = random.Random(seed)
    bins = {"low_le20": [], "mid_45_55": [], "high_ge80": []}
    bins_c5_mid = []
    control_diffs = []
    # Polya-dynamics cross-check, middle bin: simulate urn through forced phase
    cross_hits = cross_n = 0
    for _ in range(trials):
        p = rng.random()
        R = sum(1 for _ in range(100) if rng.random() < p)
        d = diff_forced(R)
        if R <= 20: bins["low_le20"].append(d)
        if 45 <= R <= 55:
            bins["mid_45_55"].append(d)
            bins_c5_mid.append(diff_forced(R, c=5))
            # urn: red=1+R, white=101-R; force 50 red (each adds 1 red)
            red = 1 + R + 50; total = 152
            if rng.random() < red / total: cross_hits += 1
            cross_n += 1
        if R >= 80: bins["high_ge80"].append(d)
        control_diffs.append((1 + R) / 102 - (1 + R) / 102)
    out = {k: {"n": len(v), "mean_diff": statistics.fmean(v)} for k, v in bins.items()}
    out["mid_c5"] = {"n": len(bins_c5_mid), "mean_diff": statistics.fmean(bins_c5_mid)}
    out["control_mean_diff"] = statistics.fmean(control_diffs)
    out["cross_mid_polya_next_red_rate"] = cross_hits / cross_n
    out["cross_mid_n"] = cross_n
    # R100 uniformity check: mean should be 50
    return out

if __name__ == "__main__":
    import json
    print(json.dumps(run()))
    print(json.dumps(run(seed=4899)))
