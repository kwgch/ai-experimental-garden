"""exp486 追試: 観測選別と潜在選別で相関の育ち方が違うか。

a=1 では K~Bin(n,p), p~U(0,1) より K は 0..n 一様。観測割合 q=K/n で
q1+q2>1.5 選別すると相関は n によらず -0.5 のはずだが、潜在 p の相関は
事後平均 (K+1)/(n+2) 経由で希釈され n とともに -0.5 へ育つ。
逆に潜在選別後に n 回引きで測ると観測相関が希釈される。
あわせて min の平均/中央値と Spearman 対 Pearson を測る。
"""
import random, statistics
from exp485_transfer_hl_polya_berkson import corr

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for rank, i in enumerate(order):
        r[i] = rank
    return r

def observed_selection(n, trials=300_000, seed=486):
    rng = random.Random(seed + n)
    qs1, qs2, ps1, ps2 = [], [], [], []
    for _ in range(trials):
        p1, p2 = rng.random(), rng.random()
        k1 = rng.binomialvariate(n, p1)
        k2 = rng.binomialvariate(n, p2)
        k1 = min(max(k1, 0), n); k2 = min(max(k2, 0), n)
        if k1 + k2 > 1.5 * n:
            qs1.append(k1/n); qs2.append(k2/n); ps1.append(p1); ps2.append(p2)
    print(f"obs-sel n={n}: pass={len(qs1)/trials:.4f} corr_q={corr(qs1,qs2):+.4f} "
          f"corr_latent_p={corr(ps1,ps2):+.4f} mean_q={statistics.fmean(qs1):.4f} (selN={len(qs1)})")

def latent_selection(n, trials=300_000, seed=2486):
    rng = random.Random(seed + n)
    qs1, qs2 = [], []
    for _ in range(trials):
        p1, p2 = rng.random(), rng.random()
        if p1 + p2 > 1.5:
            k1 = rng.binomialvariate(n, p1)
            k2 = rng.binomialvariate(n, p2)
            qs1.append(min(max(k1,0),n)/n); qs2.append(min(max(k2,0),n)/n)
    print(f"latent-sel n={n}: corr_q={corr(qs1,qs2):+.4f} (selN={len(qs1)})")

def summaries(trials=400_000, seed=3486):
    rng = random.Random(seed)
    for a in (1.0, 5.0):
        xs, ys = [], []
        for _ in range(trials):
            x, y = rng.betavariate(a, a), rng.betavariate(a, a)
            if x + y > 1.5:
                xs.append(x); ys.append(y)
        mins = [min(x, y) for x, y in zip(xs, ys)]
        print(f"a={a} sum>1.5: pearson={corr(xs,ys):+.4f} spearman={corr(ranks(xs),ranks(ys)):+.4f} "
              f"min_mean={statistics.fmean(mins):.4f} min_median={statistics.median(mins):.4f} (selN={len(xs)})")

if __name__ == "__main__":
    for n in (5, 20, 100):
        observed_selection(n)
    for n in (5, 100):
        latent_selection(n)
    summaries()
