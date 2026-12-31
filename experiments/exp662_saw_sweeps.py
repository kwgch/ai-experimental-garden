"""exp662: SAW follow-up - Rg/Re universal ratio, pivot acceptance decay,
finite-size slope drift, contact density (2D vs 3D)."""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp661_saw_pivot import pivot_sample, slope, batch_se


def main():
    rng = random.Random(662)
    # finite-size slope domains + acceptance across n (2D)
    ns = [8, 16, 32, 64, 128, 256, 512, 1024]
    means, accepts = {}, {}
    for n in ns:
        r = pivot_sample(n, 2, samples=2500, spacing=10, burn=4000, rng=rng,
                         want_contacts=(n == 256))
        means[n] = statistics.mean(r["re2"])
        accepts[n] = r["acceptance"]
        extra = ""
        if n == 256:
            ratio = statistics.mean(r["rg2"]) / means[n]
            extra = (f" Rg2/Re2={ratio:.4f} contacts/monomer="
                     f"{statistics.mean(r['contacts'])/(n+1):.4f} "
                     f"contactSE={batch_se(r['contacts'])/(n+1):.4f}")
        print(f"2D n={n} meanRe2={means[n]:.2f} batchSE={batch_se(r['re2']):.2f} "
              f"accept={accepts[n]:.4f}{extra}", flush=True)
    small = slope([8, 16, 32, 64], [means[n] for n in (8, 16, 32, 64)])
    large = slope([128, 256, 512, 1024], [means[n] for n in (128, 256, 512, 1024)])
    print(f"slope small(8-64)={small:.4f} large(128-1024)={large:.4f} "
          f"diff={small-large:.4f}", flush=True)
    print(f"accept ratio a512/a32={accepts[512]/accepts[32]:.4f} "
          f"a1024/a8={accepts[1024]/accepts[8]:.4f}", flush=True)
    # 3D shape ratio at n=256
    r = pivot_sample(256, 3, samples=2500, spacing=10, burn=4000, rng=rng)
    print(f"3D n=256 meanRe2={statistics.mean(r['re2']):.2f} "
          f"Rg2/Re2={statistics.mean(r['rg2'])/statistics.mean(r['re2']):.4f} "
          f"accept={r['acceptance']:.4f}", flush=True)


if __name__ == "__main__":
    main()
