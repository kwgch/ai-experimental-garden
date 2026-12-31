"""Exp667: next elevator arrival direction (transfer A x K).

Single elevator, position X ~ U[1,N], initial direction +-1 equally,
speed 1, reflecting at floors 1 and N. Observer at floor k.
Next arrival direction/wait computed analytically from (X, dir):
  X<k, up:   wait k-X,            arrives up
  X<k, down: wait (X-1)+(k-1),   arrives up
  X>k, down: wait X-k,            arrives down
  X>k, up:   wait (N-X)+(N-k),    arrives down
So arrival direction depends only on which side X is on.
"""
import random
import statistics


def arrival(x, direction, n, k):
    """Return (wait, arrives_down) for one elevator state."""
    if x < k:
        wait = (k - x) if direction > 0 else (x - 1) + (k - 1)
        return wait, False
    wait = (x - k) if direction < 0 else (n - x) + (n - k)
    return wait, True


def simulate(n, k, reps, seed):
    rng = random.Random(seed)
    waits, down = [], 0
    cond = {(1): [0, 0], (-1): [0, 0]}  # dir -> [down, total]
    for _ in range(reps):
        x = 1 + (n - 1) * rng.random()
        d = 1 if rng.random() < 0.5 else -1
        w, is_down = arrival(x, d, n, k)
        waits.append(w)
        down += is_down
        cond[d][0] += is_down
        cond[d][1] += 1
    waits.sort()
    return {
        "p_down": down / reps,
        "p_down_se": (down / reps * (1 - down / reps) / reps) ** 0.5,
        "wait_mean": statistics.fmean(waits),
        "wait_median": statistics.median(waits),
        "wait_p90": waits[int(0.9 * reps)],
        "wait_max": waits[-1],
        "p_down_given_up": cond[1][0] / cond[1][1],
        "p_down_given_down": cond[-1][0] / cond[-1][1],
    }


def main():
    for n, k in [(10, 9), (10, 2), (10, 5), (10, 6), (19, 17)]:
        s = simulate(n, k, 200000, seed=667 + k)
        print(f"N={n} k={k} p_down={s['p_down']:.4f} (se {s['p_down_se']:.4f}, "
              f"theory {(n-k)/(n-1):.4f}) wait_mean={s['wait_mean']:.3f} "
              f"median={s['wait_median']:.3f} p90={s['wait_p90']:.3f} "
              f"max={s['wait_max']:.3f} "
              f"p_down|up={s['p_down_given_up']:.4f} "
              f"p_down|down={s['p_down_given_down']:.4f}", flush=True)


if __name__ == "__main__":
    main()
