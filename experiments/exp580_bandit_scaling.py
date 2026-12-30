"""exp580: bandit regret gap/horizon scaling (exp579 follow-up)."""
import math, random, statistics, sys
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp579_bandit import kl, regret_center, run_one

def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    results = {}
    for gap, p_sub in ((0.05, 0.55), (0.1, 0.5), (0.2, 0.4)):
        for algo in ("ts", "ucb"):
            rng = random.Random(58000 + int(gap * 1000) + (0 if algo == "ts" else 7))
            vals = [run_one(algo, (p_sub + gap, p_sub), 10000, rng)[0] for _ in range(reps)]
            m = statistics.mean(vals); sd = statistics.pstdev(vals)
            results[(gap, algo)] = m
            print(f"gap={gap} {algo}: regret mean={m:.3f} median={statistics.median(vals):.3f} "
                  f"sd={sd:.3f} se={sd/math.sqrt(reps):.3f} center={regret_center(gap,p_sub,10000):.3f}", flush=True)
    for gap in (0.05, 0.1, 0.2):
        print(f"gap={gap} ucb/ts={results[(gap,'ucb')]/results[(gap,'ts')]:.3f}")
    print(f"ts gap ratio 0.05/0.2={results[(0.05,'ts')]/results[(0.2,'ts')]:.3f}")
    rng = random.Random(58100)
    vals = [run_one("ts", (0.6, 0.5), 1000, rng)[0] for _ in range(reps)]
    m = statistics.mean(vals)
    print(f"T=1000 ts: regret mean={m:.3f} median={statistics.median(vals):.3f} "
          f"sd={statistics.pstdev(vals):.3f} center={regret_center(0.1,0.5,1000):.3f} "
          f"ratio_to_T10000={m/results[(0.1,'ts')]:.3f}")

if __name__ == "__main__":
    main()
