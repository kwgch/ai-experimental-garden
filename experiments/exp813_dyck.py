"""exp813: uniform Dyck path n=100: max height, area, components vs bridge."""
import random, statistics as st

def ways_table(n):
    # ways[step][h] = #completions to end at 0 in remaining steps, staying >=0
    W = [[0]*(n+2) for _ in range(2*n+1)]
    W[2*n][0] = 1
    for step in range(2*n-1, -1, -1):
        for h in range(n+1):
            total = 0
            if h+1 <= n: total += W[step+1][h+1]
            if h-1 >= 0: total += W[step+1][h-1]
            W[step][h] = total
    return W

def sample_dyck(n, W, rng):
    h = 0; heights = []
    for step in range(2*n):
        up = W[step+1][h+1] if h+1 <= n else 0
        down = W[step+1][h-1] if h-1 >= 0 else 0
        if rng.random() * (up+down) < up: h += 1
        else: h -= 1
        heights.append(h)
    return heights

def metrics(heights, n):
    comps = []; last = 0
    for i, h in enumerate(heights):
        if h == 0:
            comps.append((i+1-last)//2); last = i+1
    return max(heights), sum(heights), len(comps), max(comps)/n

def summarise(name, xs):
    print(f"{name} mean={st.mean(xs):.4f} median={st.median(xs):.4f} "
          f"sd={st.pstdev(xs):.4f} se={st.pstdev(xs)/len(xs)**0.5:.4f}")

def main():
    rng = random.Random(813)
    for n, reps in [(100, 40000), (25, 40000)]:
        W = ways_table(n)
        mx, ar, cp, lf = [], [], [], []
        for _ in range(reps):
            a, b, c, d = metrics(sample_dyck(n, W, rng), n)
            mx.append(a); ar.append(b); cp.append(c); lf.append(d)
        print(f"-- Dyck n={n} reps={reps}")
        summarise("max", mx); summarise("area", ar)
        summarise("components", cp); summarise("largest_frac", lf)
        print(f"max_mean/sqrt(n)={st.mean(mx)/n**0.5:.4f} area_med/mean={st.median(ar)/st.mean(ar):.4f}")
    # bridge alternative: random permutation of 100 up / 100 down
    reps = 40000; bmax = []
    steps = [1]*100 + [-1]*100
    for _ in range(reps):
        rng.shuffle(steps); h = 0; m = 0
        for s in steps:
            h += s; m = max(m, h)
        bmax.append(m)
    print("-- bridge n=100")
    summarise("bridge_max", bmax)

if __name__ == "__main__":
    main()
