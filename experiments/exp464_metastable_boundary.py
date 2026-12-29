"""exp464 follow-up to exp463 (same bundle, designed together):
where is the metastable boundary? Fluid theory: collapsed state
offers fresh*(max_retries+1); collapse iff that exceeds capacity
100 AND trigger wait exceeds deadline. So cap1 boundary fresh=50,
cap3 boundary fresh=25. Retry-budget boundary at fresh70:
budget_frac* = 100/70-1 = 0.429 (queue slope sign flips there;
near-boundary recovery is slow even below it, so slope is the
metric). Deadline sweep at fresh70 cap3, burst excess ~600 (wait
~6): deadline >=12 should never trigger, deadline<=3 collapses.
Robustness: double burst (excess ~1200, wait ~12) moves the
deadline cliff up. Reuses exp463 simulate().
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp463_retry_metastable import run, SCALE

def main():
    seeds = max(2, int(6 * SCALE))
    for fresh in (30, 40, 45, 50, 55, 60, 70):
        print("cap1 fresh", fresh, run("immediate", seeds=seeds,
              fresh=float(fresh), max_retries=1), flush=True)
    for fresh in (20, 25, 30, 40):
        print("cap3 fresh", fresh, run("immediate", seeds=seeds,
              fresh=float(fresh), max_retries=3), flush=True)
    for b in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        print("budget_frac", b, run("budget", seeds=seeds,
              budget_frac=b), flush=True)
    for d in (1, 3, 6, 12, 24):
        print("deadline", d, run("immediate", seeds=seeds,
              deadline=d), flush=True)
    for d in (6, 12, 24):
        print("burst20 deadline", d, run("immediate", seeds=seeds,
              deadline=d, burst_len=20), flush=True)

if __name__ == "__main__":
    main()
