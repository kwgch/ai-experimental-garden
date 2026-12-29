"""exp454 (Uncertainty453): sloppy quorum stale rate is far below the random-
quorum hypergeometric because first-alive preference order couples write and
read sets (a hidden quorum); liveness turnover and biased reads are what leak.
Anti-entropy steady-state stale fraction falls cliff-like in sync pairs.
Alternative: random-selection model suffices. Stale is conditioned on a
successful read; write/read availability reported separately."""
import os, random, statistics
from math import comb

SCALE = float(os.environ.get("SCALE", "1"))

def run(pup=0.7, tau=0.5, h=0.0, reps=60000, W=4, R=4, N=10, L=20,
        strict=False, bias=False, seed=45400):
    rng = random.Random(seed)
    succ = rok = stale = 0
    for _ in range(reps):
        A = [rng.random() < pup for _ in range(L)]
        w = [i for i in range(N if strict else L) if A[i]][:W]
        if len(w) < W:
            continue
        succ += 1
        B = [a if rng.random() > tau else rng.random() < pup for a in A]
        fresh = set(w)
        if h and rng.random() < h:
            hints = [i for i in w if i >= N]
            targets = [i for i in range(N) if i not in fresh]
            rng.shuffle(targets)
            fresh |= set(targets[:len(hints)])
        cand = [i for i in range(N) if B[i]]
        if bias:
            cand = sorted(cand, key=lambda i: (i >= 3, rng.random()))
        r = cand[:R]
        if len(r) < R:
            continue
        rok += 1
        if not (fresh & set(r)):
            stale += 1
    return succ / reps, rok / max(succ, 1), stale / max(rok, 1)

def sibling(pup=0.7, tau=1.0, reps=60000, seed=45401):
    rng = random.Random(seed)
    succ = sib = 0
    for _ in range(reps):
        A = [rng.random() < pup for _ in range(20)]
        w1 = [i for i in range(20) if A[i]][:4]
        B = [a if rng.random() > tau else rng.random() < pup for a in A]
        r = [i for i in range(10) if B[i]][:4]
        if len(w1) < 4 or len(r) < 4:
            continue
        succ += 1
        if not (set(w1) & set(r)):
            sib += 1
    return sib / max(succ, 1)

def anti_entropy(pairs, rounds=3000, seed=45402):
    rng = random.Random(seed + pairs)
    N, ver, cur, stale = 100, [0] * 100, 0, []
    for t in range(rounds):
        cur += 1
        for i in rng.sample(range(N), 10):
            ver[i] = cur
        for _ in range(pairs):
            a, b = rng.sample(range(N), 2)
            ver[a] = ver[b] = max(ver[a], ver[b])
        if t > 500:
            stale.append(sum(v < cur for v in ver) / N)
    return statistics.mean(stale), statistics.median(stale)

def main():
    reps = 60000 if SCALE >= 0.5 else 6000
    print(f"random_quorum_hypergeom N10W4R4={comb(6,4)/comb(10,4):.4f}", flush=True)
    for pup in (0.9, 0.8, 0.7, 0.6, 0.55, 0.5):
        for label, kw in [("strict", dict(strict=True)), ("sloppy", {}), ("h1", dict(h=1.0))]:
            s, rok, st = run(pup=pup, reps=reps, seed=45410 + int(pup * 100), **kw)
            print(f"pup{pup} {label} write_ok={s:.4f} read_ok={rok:.4f} stale={st:.5f}", flush=True)
    for tau in (0.0, 0.25, 0.5, 0.75, 1.0):
        s, rok, st = run(tau=tau, reps=reps, seed=45420 + int(tau * 100))
        print(f"tau{tau} write_ok={s:.4f} read_ok={rok:.4f} stale={st:.5f}", flush=True)
    for h in (0.0, 0.5, 1.0):
        s, rok, st = run(pup=0.5, h=h, reps=reps, seed=45430 + int(h * 10))
        print(f"handoff pup0.5 h{h} stale={st:.5f}", flush=True)
    for pup in (0.7, 0.6):
        _, _, st0 = run(pup=pup, reps=reps, seed=45440)
        _, _, st1 = run(pup=pup, bias=True, reps=reps, seed=45441)
        print(f"bias pup{pup} stale_plain={st0:.5f} stale_bias={st1:.5f} ratio={st1/max(st0,1e-9):.2f}", flush=True)
    for L in (12, 20, 40):
        s, rok, st = run(L=L, reps=reps, seed=45450 + L)
        print(f"L{L} write_ok={s:.4f} stale={st:.5f}", flush=True)
    for tau in (0.0, 0.5, 1.0):
        print(f"sibling tau{tau} rate={sibling(tau=tau, reps=reps):.5f}", flush=True)
    rounds = 3000 if SCALE >= 0.5 else 600
    for pairs in (0, 10, 50, 100, 200, 400, 1000):
        mean, med = anti_entropy(pairs, rounds=rounds)
        print(f"anti_entropy pairs{pairs} stale_mean={mean:.4f} stale_med={med:.4f}", flush=True)

if __name__ == "__main__":
    main()
