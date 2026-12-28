"""exp410: alpha-beta with correlated leaf values (Uncertainty409 follow-up).
Shared-ancestor component at varying depth/rate, path-sum model;
random / oracle / noisy-oracle ordering. b=4, d=8."""
import os, random, statistics, math

SCALE = float(os.environ.get("SCALE", "1"))
B, D = 4, 8
N = B ** D

def alphabeta(vals, mode, rng, noise=0.5):
    true = {}
    def tv(depth, idx):
        if depth == D:
            return vals[idx]
        key = (depth, idx)
        if key not in true:
            child = [tv(depth + 1, idx * B + i) for i in range(B)]
            true[key] = max(child) if depth % 2 == 0 else min(child)
        return true[key]
    count = [0]
    def ab(depth, idx, alpha, beta):
        if depth == D:
            count[0] += 1
            return vals[idx]
        kids = list(range(B))
        if mode == "random":
            rng.shuffle(kids)
        else:
            scores = []
            for i in kids:
                v = tv(depth + 1, idx * B + i)
                if mode == "noisy":
                    v += rng.gauss(0, noise)
                scores.append(v)
            kids = sorted(kids, key=lambda i: scores[i], reverse=(depth % 2 == 0))
        if depth % 2 == 0:
            v = -1e18
            for i in kids:
                v = max(v, ab(depth + 1, idx * B + i, alpha, beta))
                alpha = max(alpha, v)
                if alpha >= beta:
                    break
            return v
        v = 1e18
        for i in kids:
            v = min(v, ab(depth + 1, idx * B + i, alpha, beta))
            beta = min(beta, v)
            if alpha >= beta:
                break
        return v
    ab(0, 0, -1e18, 1e18)
    return count[0]

def make_shared(rng, anc_depth, share):
    anc = [rng.gauss(0, 1) for _ in range(B ** anc_depth)]
    block = B ** (D - anc_depth)
    return [math.sqrt(share) * anc[i // block] + math.sqrt(1 - share) * rng.gauss(0, 1)
            for i in range(N)]

def make_pathsum(rng):
    eff = {}
    vals = []
    for i in range(N):
        tot = 0.0
        for l in range(1, D + 1):
            key = (l, i // (B ** (D - l)))
            if key not in eff:
                eff[key] = rng.gauss(0, 1)
            tot += eff[key]
        vals.append(tot / math.sqrt(D))
    return vals

def run(label, make, modes=("random", "oracle", "noisy")):
    reps = max(3, int(12 * SCALE))
    for mode in modes:
        cs = []
        for r in range(reps):
            rng = random.Random(21000 + r)
            vals = make(rng)
            cs.append(alphabeta(vals, mode, rng))
        mean = statistics.mean(cs)
        print(f"{label} {mode}: reps={reps} mean={mean:.1f} median={statistics.median(cs):.1f} "
              f"sd={statistics.pstdev(cs):.1f} effbranch={mean ** (1 / D):.3f}", flush=True)

def main():
    for share in (0.0, 0.5, 0.9, 0.99):
        run(f"ancdepth6 share={share}", lambda rng, s=share: make_shared(rng, 6, s),
            modes=("random", "oracle", "noisy") if share in (0.0, 0.99) else ("random",))
    for a in (2, 4):
        run(f"ancdepth{a} share=0.9", lambda rng, a=a: make_shared(rng, a, 0.9))
    run("pathsum", make_pathsum)

if __name__ == "__main__":
    main()
