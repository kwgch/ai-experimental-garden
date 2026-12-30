#!/usr/bin/env python3
"""exp568 follow-up: diffusion-ratio sweep across the Turing threshold.

dc = 8.5676. Amplitude near threshold ~ sqrt(d-dc) if supercritical;
far above threshold saturation should bend the ratio below sqrt law.
Dominant mode should step down as linear wavelength grows with d.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from exp567_schnakenberg import simulate, dominant_mode, lam_max, peaks

DC = 8.56762746


def main():
    results = {}
    for d in (6.0, 8.0, 9.0, 10.0, 12.0, 16.0, 24.0, 32.0):
        t_final = 400.0 if d <= 10.0 else 200.0
        u, v, rms0, _, dt = simulate(d, t_final=t_final)
        m, wl = dominant_mode(u)
        idx, gaps = peaks(u)
        k, lam = lam_max(d)
        results[d] = (float(np.std(u)), m, wl)
        print(f"d={d:.0f} t={t_final:.0f} lam_max={lam:.4f} "
              f"lin_wl={2*math.pi/k if k else float('inf'):.2f} "
              f"rms0={rms0:.4f} rms={np.std(u):.4f} ratio={np.std(u)/rms0:.2f} "
              f"amp={u.max()-u.min():.3f} m={m} wl={wl:.2f} peaks={len(idx)}",
              flush=True)
    print(f"amp_ratio rms d12/d10={results[12.0][0]/results[10.0][0]:.3f} "
          f"sqrt_pred={math.sqrt((12-DC)/(10-DC)):.3f}")
    print(f"amp_ratio rms d24/d12={results[24.0][0]/results[12.0][0]:.3f} "
          f"sqrt_pred={math.sqrt((24-DC)/(12-DC)):.3f}")
    print(f"wl_ratio d32/d10={results[32.0][2]/results[10.0][2]:.3f} "
          f"modes=" + ",".join(str(results[d][1]) for d in sorted(results)))


if __name__ == "__main__":
    main()
