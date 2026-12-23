"""Exp003: majority dynamics x network degree (ER graph).

n=401, mean degree 4 vs 20, initial A prob 0.55 iid,
synchronous majority of neighbours+self (tie: keep), max 100 steps,
300 trials each, seed=20261223. Stdlib only.
"""
import random
import statistics

N = 401
TRIALS = 300
MAX_STEPS = 100
P0 = 0.55


def er_graph(rng, mean_degree):
    p = mean_degree / (N - 1)
    adj = [[] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < p:
                adj[i].append(j)
                adj[j].append(i)
    return adj


def run_trial(rng, mean_degree):
    adj = er_graph(rng, mean_degree)
    state = tuple(1 if rng.random() < P0 else 0 for _ in range(N))
    prev2 = None
    outcome = "unresolved"
    steps = 0
    for steps in range(1, MAX_STEPS + 1):
        new = []
        for i in range(N):
            votes = state[i] + sum(state[j] for j in adj[i])
            total = 1 + len(adj[i])
            if 2 * votes > total:
                new.append(1)
            elif 2 * votes < total:
                new.append(0)
            else:
                new.append(state[i])
        new = tuple(new)
        if new == state:
            outcome = "fixed"
            state = new
            break
        if prev2 is not None and new == prev2:
            outcome = "two_cycle"
            state = new
            break
        prev2, state = state, new
    return outcome, sum(state) / N, steps


def main():
    rng = random.Random(20261223)
    results = {}
    for degree in (4, 20):
        rows = [run_trial(rng, degree) for _ in range(TRIALS)]
        all_a = sum(1 for o, frac, _ in rows if o == "fixed" and frac == 1.0)
        all_b = sum(1 for o, frac, _ in rows if o == "fixed" and frac == 0.0)
        fixed_mixed = sum(1 for o, frac, _ in rows
                          if o == "fixed" and 0.0 < frac < 1.0)
        two_cycle = sum(1 for o, _, _ in rows if o == "two_cycle")
        unresolved = sum(1 for o, _, _ in rows if o == "unresolved")
        mean_frac = statistics.mean(frac for _, frac, _ in rows)
        mean_steps = statistics.mean(s for _, _, s in rows)
        results[degree] = {
            "all_a_rate": all_a / TRIALS,
            "non_fixed_rate": (two_cycle + unresolved) / TRIALS,
        }
        print(f"degree={degree} trials={TRIALS}")
        print(f"  all_A={all_a} ({all_a/TRIALS:.3f})  all_B={all_b} "
              f"({all_b/TRIALS:.3f})  fixed_mixed={fixed_mixed} "
              f"({fixed_mixed/TRIALS:.3f})")
        print(f"  two_cycle={two_cycle} ({two_cycle/TRIALS:.3f})  "
              f"unresolved={unresolved} ({unresolved/TRIALS:.3f})")
        print(f"  mean_final_A_frac={mean_frac:.4f}  "
              f"mean_steps={mean_steps:.2f}")
    d_all = results[20]["all_a_rate"] - results[4]["all_a_rate"]
    d_nonfixed = results[4]["non_fixed_rate"] - results[20]["non_fixed_rate"]
    print(f"diff_all_A_rate(20-4)={d_all:.3f}")
    print(f"diff_non_fixed_rate(4-20)={d_nonfixed:.3f}")


if __name__ == "__main__":
    main()
