"""exp579: 2-arm Bernoulli bandit TS vs UCB1 vs eps-greedy, swap robustness."""
import math, random, statistics, sys

def kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

def regret_center(gap, p_sub, T):
    return gap * math.log(T) / kl(p_sub, p_sub + gap)

def run_one(algo, probs, T, rng, swap_at=None, eps=0.05):
    n = [0, 0]; s = [0, 0]; regret = 0.0; pulls_sub = 0
    cur = list(probs)
    for t in range(1, T + 1):
        if swap_at is not None and t == swap_at:
            cur = [cur[1], cur[0]]
        best = 0 if cur[0] >= cur[1] else 1
        if algo == "ts":
            x0 = rng.betavariate(1 + s[0], 1 + n[0] - s[0])
            x1 = rng.betavariate(1 + s[1], 1 + n[1] - s[1])
            arm = 0 if x0 >= x1 else 1
        elif algo == "ucb":
            if n[0] == 0: arm = 0
            elif n[1] == 0: arm = 1
            else:
                u0 = s[0] / n[0] + math.sqrt(2 * math.log(t) / n[0])
                u1 = s[1] / n[1] + math.sqrt(2 * math.log(t) / n[1])
                arm = 0 if u0 >= u1 else 1
        else:  # eps greedy, ties/unpulled -> arm0 first via mean 0.5 prior
            if rng.random() < eps:
                arm = rng.randrange(2)
            else:
                m0 = s[0] / n[0] if n[0] else 0.5
                m1 = s[1] / n[1] if n[1] else 0.5
                arm = 0 if m0 >= m1 else 1
        if arm != best:
            regret += cur[best] - cur[arm]; pulls_sub += 1
        n[arm] += 1
        if rng.random() < cur[arm]:
            s[arm] += 1
    return regret, pulls_sub

def summarize(name, vals, pulls):
    m = statistics.mean(vals); sd = statistics.pstdev(vals)
    print(f"{name}: regret mean={m:.3f} median={statistics.median(vals):.3f} "
          f"sd={sd:.3f} se={sd/math.sqrt(len(vals)):.3f} "
          f"pulls_sub mean={statistics.mean(pulls):.1f} median={statistics.median(pulls):.1f} "
          f"q90={sorted(vals)[int(0.9*len(vals))]:.2f}", flush=True)
    return m

def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    T = 10000; probs = (0.6, 0.5)
    print(f"center TS regret={regret_center(0.1,0.5,T):.3f} pulls={math.log(T)/kl(0.5,0.6):.1f} "
          f"UCB pulls center={2*math.log(T)/0.01:.1f} eps regret explore={0.05/2*T*0.1:.1f}")
    means = {}
    for algo in ("ts", "ucb", "eps"):
        rng = random.Random(57900 + {"ts":1,"ucb":2,"eps":3}[algo])
        vals, pulls = [], []
        for _ in range(reps):
            r, p = run_one(algo, probs, T, rng)
            vals.append(r); pulls.append(p)
        means[algo] = summarize(algo, vals, pulls)
    print(f"ratio ucb/ts={means['ucb']/means['ts']:.3f} eps/ts={means['eps']/means['ts']:.3f}")
    for algo in ("ts", "eps", "ucb"):
        rng = random.Random(57950 + {"ts":1,"ucb":2,"eps":3}[algo])
        vals, pulls = [], []
        for _ in range(reps):
            r, p = run_one(algo, probs, T, rng, swap_at=T // 2)
            vals.append(r); pulls.append(p)
        means[algo + "_swap"] = summarize(algo + "_swap", vals, pulls)
    print(f"swap eps/ts={means['eps_swap']/means['ts_swap']:.3f} ucb/ts={means['ucb_swap']/means['ts_swap']:.3f}")

if __name__ == "__main__":
    main()
