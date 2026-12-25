"""Exp086: Abelian (BTW) sandpile avalanches on LxL, open boundaries.

Drop one chip (uniform or centre), stabilise with batch toppling
(k = h//4 at once; abelian property makes total topplings and final
configuration independent of toppling order).  Avalanche size s =
total topplings, area = distinct cells that toppled.
"""
import random, math, sys

def stabilise(grid, L, idx):
    """Add one chip at idx and stabilise in place. Return (s, area, loss)."""
    grid[idx] += 1
    s = 0
    loss = 0
    touched = set()
    stack = [idx] if grid[idx] >= 4 else []
    while stack:
        i = stack.pop()
        h = grid[i]
        if h < 4:
            continue
        k = h // 4
        grid[i] = h - 4 * k
        s += k
        touched.add(i)
        x, y = i % L, i // L
        for j, inside in ((i - 1, x > 0), (i + 1, x < L - 1),
                          (i - L, y > 0), (i + L, y < L - 1)):
            if inside:
                grid[j] += k
                if grid[j] >= 4:
                    stack.append(j)
            else:
                loss += k
    return s, len(touched), loss

def naive_stabilise(grid, L, idx):
    """One-chip-at-a-time reference implementation for tests."""
    grid = list(grid)
    grid[idx] += 1
    s = 0
    loss = 0
    while True:
        hot = [i for i, h in enumerate(grid) if h >= 4]
        if not hot:
            return grid, s, loss
        i = hot[0]
        grid[i] -= 4
        s += 1
        x, y = i % L, i // L
        for j, inside in ((i - 1, x > 0), (i + 1, x < L - 1),
                          (i - L, y > 0), (i + L, y < L - 1)):
            if inside:
                grid[j] += 1
            else:
                loss += 1

def run(L, drops, burn, seed, mode="uniform"):
    rng = random.Random(seed)
    grid = [0] * (L * L)
    centre = (L // 2) * L + L // 2
    def pick():
        return centre if mode == "centre" else rng.randrange(L * L)
    for _ in range(burn):
        stabilise(grid, L, pick())
    sizes = []
    areas = []
    for _ in range(drops):
        s, a, _ = stabilise(grid, L, pick())
        sizes.append(s)
        areas.append(a)
    mean = sum(sizes) / drops
    var = sum((v - mean) ** 2 for v in sizes) / drops
    return dict(
        L=L, drops=drops, mode=mode,
        p0=sum(1 for v in sizes if v == 0) / drops,
        mean=mean, se=math.sqrt(var / drops),
        mean_area=sum(areas) / drops,
        max_s=max(sizes),
        p_ge10=sum(1 for v in sizes if v >= 10) / drops,
        p_ge100=sum(1 for v in sizes if v >= 100) / drops,
        p_ge1000=sum(1 for v in sizes if v >= 1000) / drops,
        mean_height=sum(grid) / (L * L),
        height_frac=[sum(1 for h in grid if h == v) / (L * L) for v in range(4)],
    )

def show(r):
    ratio = r["p_ge100"] / r["p_ge10"] if r["p_ge10"] else float("nan")
    print(f"L={r['L']} mode={r['mode']} drops={r['drops']} p0={r['p0']:.4f} "
          f"mean_s={r['mean']:.3f} se={r['se']:.3f} mean_area={r['mean_area']:.3f} "
          f"max_s={r['max_s']} max/L2={r['max_s'] / r['L'] ** 2:.2f} "
          f"P>=10={r['p_ge10']:.4f} P>=100={r['p_ge100']:.4f} "
          f"P>=1000={r['p_ge1000']:.5f} ratio100/10={ratio:.4f} "
          f"mean_h={r['mean_height']:.4f} hfrac="
          + "/".join(f"{v:.3f}" for v in r["height_frac"]))

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261225
    show(run(32, 30000, 30000, seed))
    show(run(32, 15000, 30000, seed + 1))          # second seed: noise scale
    show(run(64, 20000, 60000, seed))
    show(run(32, 15000, 30000, seed, mode="centre"))  # robustness variant
