"""exp785 transfer JxK: traffic signal wait, median pinned at boundary."""
import random, statistics

def wait(t, C, R):
    t %= C
    return (R - t) if t < R else 0.0

def exact(C, r):
    R = r * C
    return R * R / (2 * C), max(0.0, R - C / 2)

def sim(C, r, reps=200000, seed=785, window=None):
    rng = random.Random(seed)
    R = r * C
    if window is None:
        ws = [wait(rng.uniform(0, C), C, R) for _ in range(reps)]
    else:
        start, width = window
        ws = [wait(start + rng.uniform(0, width), C, R) for _ in range(reps)]
    return ws

def summarize(ws):
    return (statistics.mean(ws), statistics.median(ws),
            sum(w > 15 for w in ws) / len(ws),
            statistics.pstdev(ws) / len(ws) ** 0.5)

if __name__ == "__main__":
    for r in (0.3, 0.5, 0.7):
        ws = sim(60, r)
        m, med, p15, se = summarize(ws)
        em, emed = exact(60, r)
        print(f"r={r} mean={m:.3f} (exact {em:.3f}, se {se:.3f}) median={med:.3f} "
              f"(exact {emed:.3f}) P(>15)={p15:.3f} P(0)={sum(w==0 for w in ws)/len(ws):.3f}")
    for name, win in (("platoon_red_start", (0, 10)), ("platoon_green_start", (30, 10))):
        ws = sim(60, 0.5, window=win)
        m, med, p15, se = summarize(ws)
        print(f"{name} mean={m:.3f} median={med:.3f} se={se:.3f}")
    ws = sim(120, 0.5)
    m, med, p15, se = summarize(ws)
    print(f"C120 r=0.5 mean={m:.3f} median={med:.3f} se={se:.3f}")
