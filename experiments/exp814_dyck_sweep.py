"""exp814: Dyck sweep n=25/100/400, primitive conditioning, midpoint height."""
import random, statistics as st
from exp813_dyck import ways_table, sample_dyck, metrics, summarise

def main():
    rng = random.Random(814)
    for n, reps in [(25, 20000), (100, 20000), (400, 8000)]:
        W = ways_table(n)
        mx, ar, cp = [], [], []
        prim = 0; mid = []
        for _ in range(reps):
            hs = sample_dyck(n, W, rng)
            a, b, c, d = metrics(hs, n)
            mx.append(a); ar.append(b); cp.append(c)
            if c == 1: prim += 1
            if n == 100: mid.append(hs[n-1])
        print(f"-- n={n} reps={reps} max_mean={st.mean(mx):.3f} "
              f"max/sqrt(n)={st.mean(mx)/n**0.5:.4f} area/n^1.5={st.mean(ar)/n**1.5:.4f} "
              f"components_mean={st.mean(cp):.4f} primitive_frac={prim/reps:.4f}")
        if n == 100:
            summarise("midpoint_height", mid)
    # primitive Dyck n=100: up + Dyck(99) shifted + down
    n = 100; W = ways_table(n-1); reps = 20000; mx = []
    for _ in range(reps):
        hs = [1] + [h+1 for h in sample_dyck(n-1, W, rng)] + [0]
        mx.append(max(hs))
    print("-- primitive n=100")
    summarise("primitive_max", mx)

if __name__ == "__main__":
    main()
