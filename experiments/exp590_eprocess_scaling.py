#!/usr/bin/env python3
"""exp590 follow-up: lambda sweep and level scaling for exp589 e-process."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp589_transfer_lb_eprocess import simulate, show, tilted


def main():
    for lam, level, reps, seed in [
        (0.1, 20, 60000, 591),
        (0.9, 20, 200000, 592),
        (0.5, 100, 200000, 593),
    ]:
        p_t, drift, tau_pred = tilted(lam, level)
        print(f"theory lam={lam} level={level}: tilted p={p_t} "
              f"drift={drift:.4f} tau~{tau_pred:.1f}")
        show("sim", simulate(lam, level, reps, seed))


if __name__ == "__main__":
    main()
