"""exp153: SIR final size vs major-outbreak probability.

Same R0, two infectious-period distributions:
- Markov (exponential period, Gillespie): offspring ~ Geometric(mean R0),
  extinction prob 1/R0.
- Fixed period (Reed-Frost generations): offspring ~ Poisson(R0),
  extinction q = exp(R0(q-1)).
Final size conditional on a major outbreak should satisfy
z = 1 - exp(-R0 z) in both. Unconditional mean/median separate:
at R0=1.5 Markov major prob 1/3 < 1/2 so median is a minor outbreak,
fixed-period major prob 0.583 > 1/2 so median jumps to the major size.
Alternative mechanism (deterministic ODE / Poisson offspring for both)
predicts major prob = z and unconditional mean = z in both cases.
"""
import math
import random
import statistics
import sys

N = 2000


def final_size_z(r0):
    z = 0.5
    for _ in range(200):
        z = 1.0 - math.exp(-r0 * z)
    return z


def sir_markov(r0, rng, n=N, i0=1):
    """Gillespie SIR, gamma=1, beta=r0. Returns total ever infected."""
    s, i, total = n - i0, i0, i0
    while i > 0:
        inf_rate = r0 * s * i / n
        rec_rate = float(i)
        if rng.random() < inf_rate / (inf_rate + rec_rate):
            s -= 1
            i += 1
            total += 1
        else:
            i -= 1
    return total


def sir_fixed(r0, rng, n=N, i0=1):
    """Reed-Frost: each susceptible escapes a generation with
    prob exp(-r0 * I / n). Returns total ever infected."""
    s, i, total = n - i0, i0, i0
    while i > 0 and s > 0:
        p_escape = math.exp(-r0 * i / n)
        new = sum(1 for _ in range(s) if rng.random() > p_escape)
        s -= new
        total += new
        i = new
    return total


def summarize(label, totals, n=N):
    fracs = [t / n for t in totals]
    major = [f for f in fracs if f > 0.05]
    p_major = len(major) / len(fracs)
    se_p = math.sqrt(p_major * (1 - p_major) / len(fracs))
    mean = statistics.mean(fracs)
    se_mean = statistics.stdev(fracs) / len(fracs) ** 0.5
    med = statistics.median(fracs)
    if major:
        cm = statistics.mean(major)
        cse = (statistics.stdev(major) / len(major) ** 0.5
               if len(major) > 1 else 0.0)
    else:
        cm = cse = float("nan")
    print(f"{label}: reps={len(fracs)} p_major={p_major:.4f} (SE {se_p:.4f}) "
          f"cond_major_mean={cm:.4f} (SE {cse:.4f}, n_major={len(major)}) "
          f"uncond_mean={mean:.4f} (SE {se_mean:.4f}) median={med:.4f} "
          f"mean_total_count={statistics.mean(totals):.2f}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    reps = 30 if smoke else 800
    print(f"theory z: R0=1.5 {final_size_z(1.5):.4f} R0=2 {final_size_z(2.0):.4f} "
          f"R0=3 {final_size_z(3.0):.4f}", flush=True)
    conds = [
        ("markov R0=2", lambda rng: sir_markov(2.0, rng), 153001),
        ("fixed  R0=2", lambda rng: sir_fixed(2.0, rng), 153101),
        ("markov R0=1.5", lambda rng: sir_markov(1.5, rng), 153201),
        ("fixed  R0=1.5", lambda rng: sir_fixed(1.5, rng), 153301),
        ("markov R0=0.8", lambda rng: sir_markov(0.8, rng), 153401),
        ("markov R0=3 (robustness)", lambda rng: sir_markov(3.0, rng), 153501),
        ("markov R0=1.5 I0=10 (robustness)",
         lambda rng: sir_markov(1.5, rng, i0=10), 153601),
        ("markov R0=2 altseed",
         lambda rng: sir_markov(2.0, rng), 777153),
    ]
    for label, fn, base in conds:
        r = 200 if (not smoke and "altseed" in label) else reps
        totals = [fn(random.Random(base + k)) for k in range(r)]
        summarize(label, totals)


if __name__ == "__main__":
    main()
