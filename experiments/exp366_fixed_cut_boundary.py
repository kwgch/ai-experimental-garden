"""exp366: where does fixed-cut riffle TV advantage return? Exact TV sweep
in (n,k) reusing exp364 descent-mask method (Uncertainty366)."""
import sys
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp364_fixed_cut_tv import exact_tv

def main(scale=1.0):
    pts = [(8,3),(16,3),(10,3),(12,3),(14,3),(18,3),
           (6,2),(8,2),(10,2),(12,2),(16,2)]
    if scale < 0.5:
        pts = [(8,3),(12,3),(8,2)]
    for n,k in pts:
        tvf, tvb = exact_tv(n,k)
        print(f"RESULT n={n} k={k} a={2**k} a_over_n={2**k/n:.3f} "
              f"TV_fixed={tvf:.6f} TV_binom={tvb:.6f} ratio={tvf/tvb:.4f}", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
