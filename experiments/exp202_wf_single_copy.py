"""exp202 (Uncertainty202): Wright-Fisher single copy.
Neutral fixation 1/(2N), conditional fixation time ~4N, loss ~0.106N.
Selection: diffusion u=(1-exp(-4Ns p))/(1-exp(-4Ns)), p=1/(2N).
"""
import sys
import numpy as np

def wf(rng, N, trials, s=0.0, start=1, max_gen=100000):
    """Return (fixed bool array, absorption generation array)."""
    copies = np.full(trials, start, dtype=np.int64)
    t_abs = np.full(trials, -1, dtype=np.int64)
    alive = np.ones(trials, bool)
    gen = 0
    while alive.any() and gen < max_gen:
        gen += 1
        idx = np.where(alive)[0]
        p = copies[idx] / (2 * N)
        if s:
            p = p * (1 + s) / (1 + s * p)
        copies[idx] = rng.binomial(2 * N, p)
        done = (copies[idx] == 0) | (copies[idx] == 2 * N)
        t_abs[idx[done]] = gen
        alive[idx[done]] = False
    return copies == 2 * N, t_abs

def report(label, rng, N, trials, s=0.0):
    fixed, t = wf(rng, N, trials, s=s)
    fr = fixed.mean()
    se = np.sqrt(fr * (1 - fr) / trials)
    tf, tl = t[fixed], t[~fixed]
    print(f"{label}: N={N} s={s} trials={trials} fix_rate={fr:.5f} se={se:.5f} "
          f"n_fixed={fixed.sum()}", flush=True)
    if len(tf):
        print(f"  cond_fix_time mean={tf.mean():.1f} se={tf.std(ddof=1)/np.sqrt(len(tf)):.1f} "
              f"median={np.median(tf):.1f} sd={tf.std(ddof=1):.1f}")
    print(f"  cond_loss_time mean={tl.mean():.2f} median={np.median(tl):.1f} "
          f"p_loss_gen1={(tl == 1).mean():.4f}")
    return fr, tf, tl

def run(seed=202, scale=1):
    rng = np.random.default_rng(seed)
    t = lambda x: max(100, int(x * scale))
    report("neutral", rng, 100, t(200000))
    report("neutral_seed2", np.random.default_rng(seed + 999), 100, t(100000))
    report("s005", rng, 100, t(100000), s=0.05)
    report("s02", rng, 100, t(60000), s=0.2)
    report("neutral_N25", rng, 25, t(100000))

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    run(scale=scale)
