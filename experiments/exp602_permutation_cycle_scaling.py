"""exp602 follow-up (exp601 transfer A x B): scaling in n and theta sweep."""
import math, random, statistics
from exp601_transfer_ab_permutation_cycles import cycle_lengths, elem_cycle_len, exact_p_largest_over_half, crp, GAMMA

def run_n(n, reps, rng):
    base = list(range(n)); pooled, elem, largest = [], [], []
    for _ in range(reps):
        perm = base[:]; rng.shuffle(perm)
        lens = cycle_lengths(perm)
        pooled.extend(lens); elem.append(elem_cycle_len(perm))
        largest.append(max(lens) / n)
    cm, em = statistics.median(pooled), statistics.median(elem)
    print(f"n={n} reps={reps} count_median={cm} theory={math.sqrt(n)*math.exp(-GAMMA/2):.2f} "
          f"elem_median={em} ratio={em/cm:.2f} largest_mean={statistics.mean(largest):.4f} "
          f"P(>0.5)={sum(x>0.5 for x in largest)/reps:.4f} exact={exact_p_largest_over_half(n):.4f}")
    return em / cm

def main():
    rng = random.Random(602)
    ratios = []
    for n, reps in [(100, 20000), (1000, 5000), (10000, 1000), (100000, 200)]:
        ratios.append((n, run_n(n, reps, rng)))
    xs = [math.log(n) for n, _ in ratios]; ys = [math.log(r) for _, r in ratios]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)
    print(f"log-log slope of median ratio = {slope:.4f} (theory 0.5)")
    for th in [0.5, 1.0, 2.0, 5.0]:
        nn, rr = 5000, 1000
        res = [crp(th, nn, rng) for _ in range(rr)]
        print(f"CRP theta={th} n={nn} tables mean={statistics.mean(a for a,_ in res):.3f} "
              f"theory={sum(th/(th+i) for i in range(nn)):.3f} elem frac mean={statistics.mean(b/nn for _,b in res):.4f} theory={1/(1+th):.4f}")

if __name__ == "__main__":
    main()
