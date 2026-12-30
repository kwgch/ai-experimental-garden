"""exp560: alienation radius sweep for 3-candidate Hotelling (exp559系)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp559_hotelling import (GRID, best_response, mover_share, nash_count,
                              shares)


def main():
    q = [0.25, 0.5, 0.75]
    for r in [0.20, 0.25, 0.30, 0.35, 0.37, 0.38, 0.40, 0.45]:
        n, ex = nash_count(3, r=r, examples=4)
        qs = shares(q, r=r)
        gains = []
        for i in range(3):
            opp = q[:i] + q[i + 1:]
            best, _ = best_response(opp, r=r)
            gains.append(best - qs[i])
        print(f"r={r:.2f} nash_ordered={n} examples={ex} "
              f"quartile_shares={[round(s, 4) for s in qs]} "
              f"turnout={sum(qs):.4f} quartile_max_gain={max(gains):.4f}",
              flush=True)


if __name__ == "__main__":
    main()
