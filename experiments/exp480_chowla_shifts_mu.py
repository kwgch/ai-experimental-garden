#!/usr/bin/env python3
"""exp480 follow-up: Chowla shifts, three-point, Mobius version, block variance.

Same sieve as exp479. Questions: do h=2,3,4,6,10 and the three-point mean
live on the same finite-size scale as h=1? Does mu(n)mu(n+1) mirror lambda,
with joint-nonzero fraction = prod_p (1-2/p^2) = 0.3226 (local factor)?
Block-sum variance ratio ~1 tests long-range dependence of t_n.
"""
import importlib.util
import math
import os
import sys
import time

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "exp479", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "exp479_chowla_liouville.py"))
_e479 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e479)


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    t0 = time.time()
    lam, mu = _e479.lambda_mu(N + 12)
    print(f"sieve N={N} {time.time()-t0:.1f}s")
    base = lam[1:N + 1].astype(np.int16)
    for h in [1, 2, 3, 4, 6, 10]:
        s = int((base * lam[1 + h:N + 1 + h]).sum(dtype=np.int64))
        print(f"shift h={h} C={s/N:.6f} z={s/math.sqrt(N):.2f}")
    triple = int((base * lam[2:N + 2] * lam[3:N + 3]).sum(dtype=np.int64))
    print(f"three-point mean={triple/N:.6f} z={triple/math.sqrt(N):.2f}")
    m0 = mu[1:N + 1].astype(np.int16)
    m1 = mu[2:N + 2]
    both = int(((m0 != 0) & (m1 != 0)).sum())
    s = int((m0 * m1).sum(dtype=np.int64))
    print(f"mu joint nonzero fraction={both/N:.6f} (local factor 0.3226) "
          f"mu corr raw={s/N:.6f} normalized={s/both:.6f} "
          f"z_norm={s/math.sqrt(both):.2f}")
    t = (base * lam[2:N + 2]).astype(np.float64)
    B = 100_000
    nb = N // B
    blocks = t[:nb * B].reshape(nb, B).sum(axis=1)
    print(f"blocks B={B} nb={nb} mean={blocks.mean():.1f} "
          f"var/B={blocks.var(ddof=1)/B:.3f} "
          f"block mean sd={blocks.std(ddof=1)/B:.6f} "
          f"neg fraction={(blocks<0).mean():.3f}")
    print(f"elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
