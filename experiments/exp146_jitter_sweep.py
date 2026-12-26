"""Exp146 (Uncertainty147): jitter-amplitude sweep for NN graph.
Does mutual rate / indegree stay flat from near-lattice to Poisson-like,
while d1 moves? Reuses exp143 nn_grid/summarize."""
import importlib.util, math, random, statistics, sys, time
spec = importlib.util.spec_from_file_location(
    "exp143", "/home/hatch/workspace/experimental-garden/experiments/"
              "exp143_poisson_nearest_neighbor.py")
m143 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m143)

def run_jitter_a(a, side=45, reps=40, seed=146001):
    rng = random.Random(seed + int(a*1000))
    n = side*side; agg = []
    for _ in range(reps):
        pts = [(((i+0.5)+(rng.random()*2-1)*a)/side % 1.0,
                ((j+0.5)+(rng.random()*2-1)*a)/side % 1.0)
               for i in range(side) for j in range(side)]
        agg.append(m143.summarize(m143.nn_grid(pts), n, math.sqrt(n)))
    return agg

if __name__ == "__main__":
    t0 = time.time(); smoke = "--smoke" in sys.argv
    reps = 3 if smoke else 40
    for a in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
        m143.report(f"jitter a={a} reps={reps}", run_jitter_a(a, reps=reps))
    if not smoke:
        m143.report("jitter a=0.05 altseed reps=40",
                    run_jitter_a(0.05, reps=40, seed=999146))
        m143.report("jitter a=1.0 altseed reps=40",
                    run_jitter_a(1.0, reps=40, seed=999146))
    print(f"elapsed={time.time()-t0:.1f}s")
