"""exp319: 100 prisoners problem / permutation cycles.

Success of cycle strategy = longest cycle <= k.
Scale arg multiplies trial counts (smoke test).
"""
import math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 319

def cycle_lengths(perm):
    n = len(perm); seen = [False]*n; out = []
    for i in range(n):
        if not seen[i]:
            j, L = i, 0
            while not seen[j]:
                seen[j] = True; j = perm[j]; L += 1
            out.append(L)
    return out

def exact_success(n, k):
    # valid only when 2k >= n (at most one cycle > k)
    return 1.0 - sum(1.0/j for j in range(k+1, n+1))

def main():
    rng = random.Random(SEED)
    trials = max(200, int(20000*SCALE))
    n = 100
    longest, ncyc, fixed = [], [], []
    succ = {30:0, 40:0, 50:0, 60:0}
    for _ in range(trials):
        perm = list(range(n)); rng.shuffle(perm)
        cl = cycle_lengths(perm)
        L = max(cl); longest.append(L); ncyc.append(len(cl))
        fixed.append(sum(1 for i in range(n) if perm[i] == i))
        for k in succ:
            if L <= k: succ[k] += 1
    for k in sorted(succ):
        p = succ[k]/trials
        se = math.sqrt(p*(1-p)/trials)
        print(f"k={k} success={p:.4f} se={se:.4f} exact_formula={exact_success(n,k):.4f}")
    lm = statistics.mean(longest); lmed = statistics.median(longest)
    lse = statistics.pstdev(longest)/math.sqrt(trials)
    print(f"longest mean={lm:.2f} se={lse:.2f} median={lmed} sd={statistics.pstdev(longest):.2f} q90={sorted(longest)[int(0.9*trials)]}")
    print(f"ncycles mean={statistics.mean(ncyc):.4f} H100={sum(1/j for j in range(1,101)):.4f}")
    print(f"fixed mean={statistics.mean(fixed):.4f}")
    s_vals = [L for L in longest if L <= 50]; f_vals = [L for L in longest if L > 50]
    print(f"cond_longest success_mean={statistics.mean(s_vals):.2f} n={len(s_vals)} failure_mean={statistics.mean(f_vals):.2f} n={len(f_vals)}")
    # alternative: each prisoner opens 50 random boxes
    alt_trials = max(100, int(2000*SCALE)); indiv = 0; group = 0
    for _ in range(alt_trials):
        perm = list(range(n)); rng.shuffle(perm)
        ok_all = True
        for prisoner in range(n):
            boxes = rng.sample(range(n), 50)
            if any(perm[b] == prisoner for b in boxes):
                indiv += 1
            else:
                ok_all = False
        if ok_all: group += 1
    print(f"alt_random indiv_success={indiv/(alt_trials*n):.4f} group_success={group}/{alt_trials}")
    # robustness n=1000
    t2 = max(100, int(4000*SCALE)); s2 = 0; longest2 = []
    for _ in range(t2):
        perm = list(range(1000)); rng.shuffle(perm)
        L = max(cycle_lengths(perm)); longest2.append(L)
        if L <= 500: s2 += 1
    p2 = s2/t2
    print(f"n1000 k500 success={p2:.4f} se={math.sqrt(p2*(1-p2)/t2):.4f} exact={exact_success(1000,500):.4f} longest_mean={statistics.mean(longest2):.1f}")

if __name__ == "__main__":
    main()
