"""exp572 follow-up: dangling definition gap vs alpha and lambda (transfer A)."""
import sys, statistics
sys.path.insert(0, '/home/hatch/workspace/experimental-garden/experiments')
from exp571_transfer_a_pagerank_dangling import run_one

def main():
    for alpha, lam in [(0.5, 3.0), (0.85, 3.0), (0.95, 3.0), (0.99, 3.0),
                       (0.85, 1.5), (0.85, 6.0)]:
        rows = [run_one(alpha=alpha, lam=lam, seed=2000+s) for s in range(6)]
        def m(k): return statistics.mean(r[k] for r in rows)
        def sd(k): return statistics.pstdev(r[k] for r in rows)
        print(f"alpha={alpha} lam={lam} f={m('f_dangling'):.4f} "
              f"spearman_US={m('spearman_US'):.4f}+-{sd('spearman_US'):.4f} "
              f"massS={m('mass_dangling_S'):.4f} massU={m('mass_dangling_U'):.4f} "
              f"ratio={m('mass_ratio_SU'):.2f} top20dangS={m('top20_dangling_S'):.1f} "
              f"top20overlap={m('top20_overlap_US'):.1f}")

if __name__ == '__main__':
    main()
