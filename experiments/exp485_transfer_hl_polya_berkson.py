"""exp485 転移H×L: 自己強化(Polya壺)の強さは選別(Berkson)相関をどう変えるか。

独立な2壺の極限割合 p1,p2 ~ Beta(a,a) iid (a=1/c, c=追加量/初期量)。
合計選別 p1+p2>1.5 は合流点(collider)条件付けで負相関を作るはず (exp021 の
定量形を exp042/259 の基質へ転移)。強化が強い(a小・U型)ほど各壺が端に寄り、
選別相関は弱まる、という衝突の賭け。積型選別(両方>0.75)は因数分解で相関0の対照。
"""
import random, statistics

def corr(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    cov = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / len(xs)
    vx = sum((x-mx)**2 for x in xs) / len(xs)
    vy = sum((y-my)**2 for y in ys) / len(ys)
    return cov / (vx*vy) ** 0.5

def run_a(a, n=400_000, seed=485):
    rng = random.Random(seed + int(a*10))
    p1 = [rng.betavariate(a, a) for _ in range(n)]
    p2 = [rng.betavariate(a, a) for _ in range(n)]
    print(f"a={a} uncond corr={corr(p1,p2):+.4f} mean={statistics.fmean(p1):.4f} sd={statistics.pstdev(p1):.4f}")
    for name, cond in [("sum>1.5", lambda x, y: x+y > 1.5),
                       ("sum>1.2", lambda x, y: x+y > 1.2),
                       ("|sum-1.5|<0.05", lambda x, y: abs(x+y-1.5) < 0.05),
                       ("max>0.9", lambda x, y: max(x, y) > 0.9),
                       ("both>0.75", lambda x, y: x > 0.75 and y > 0.75)]:
        xs = [x for x, y in zip(p1, p2) if cond(x, y)]
        ys = [y for x, y in zip(p1, p2) if cond(x, y)]
        if len(xs) > 100:
            print(f"a={a} {name}: pass={len(xs)/n:.4f} mean={statistics.fmean(xs):.4f} "
                  f"sd={statistics.pstdev(xs):.4f} corr={corr(xs,ys):+.4f} (selN={len(xs)})")

def polya_pair(rng, draws=2000):
    # 初期 赤1黒1、引いた色を1追加。観測割合を返す
    r = b = 1
    for _ in range(draws):
        if rng.random() < r / (r + b):
            r += 1
        else:
            b += 1
    return (r - 1) / draws

def robustness(pairs=20_000, seed=1485):
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(pairs):
        x, y = polya_pair(rng), polya_pair(rng)
        if x + y > 1.5:
            xs.append(x); ys.append(y)
    print(f"polya finite2000 sum>1.5: pass={len(xs)/pairs:.4f} mean={statistics.fmean(xs):.4f} corr={corr(xs,ys):+.4f} (selN={len(xs)})")

if __name__ == "__main__":
    for a in (0.5, 1.0, 2.0, 5.0):
        run_a(a)
    robustness()
