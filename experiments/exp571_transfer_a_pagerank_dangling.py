"""exp571 transfer A: PageRank dangling-node definition U vs S vs D."""
import math, random, statistics

def poisson(rng, lam):
    L = math.exp(-lam); k = 0; p = 1.0
    while True:
        p *= rng.random()
        if p <= L: return k
        k += 1

def make_graph(n, lam, seed):
    rng = random.Random(seed)
    edges = []  # (src, dst)
    outdeg = [0]*n; indeg = [0]*n
    for i in range(n):
        d = poisson(rng, lam); outdeg[i] = d
        for _ in range(d):
            j = rng.randrange(n); edges.append((i, j)); indeg[j] += 1
    return edges, outdeg, indeg

def pagerank(n, edges, outdeg, alpha, mode, tol=1e-12):
    dangling = [i for i in range(n) if outdeg[i] == 0]
    r = [1.0/n]*n
    for _ in range(10000):
        new = [(1-alpha)/n]*n
        dmass = sum(r[i] for i in dangling)
        if mode == 'U':
            add = alpha*dmass/n
            new = [x+add for x in new]
        elif mode == 'S':
            for i in dangling: new[i] += alpha*r[i]
        elif mode == 'D':
            pass
        for (i, j) in edges:
            new[j] += alpha*r[i]/outdeg[i]
        err = sum(abs(new[i]-r[i]) for i in range(n))
        r = new
        if err < tol: break
    return r

def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    rk = [0.0]*len(v); i = 0
    while i < len(v):
        j = i
        while j+1 < len(v) and v[order[j+1]] == v[order[i]]: j += 1
        avg = (i+j)/2 + 1
        for k in range(i, j+1): rk[order[k]] = avg
        i = j+1
    return rk

def spearman(a, b):
    ra, rb = ranks(a), ranks(b); n = len(a)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((ra[i]-ma)*(rb[i]-mb) for i in range(n))
    den = math.sqrt(sum((x-ma)**2 for x in ra)*sum((x-mb)**2 for x in rb))
    return num/den

def topk(v, k=20):
    return set(sorted(range(len(v)), key=lambda i: -v[i])[:k])

def run_one(n=2000, lam=3.0, alpha=0.85, seed=0):
    edges, outdeg, indeg = make_graph(n, lam, seed)
    dang = set(i for i in range(n) if outdeg[i] == 0)
    pr = {m: pagerank(n, edges, outdeg, alpha, m) for m in 'USD'}
    out = {'f_dangling': len(dang)/n}
    out['spearman_US'] = spearman(pr['U'], pr['S'])
    out['spearman_UD'] = spearman(pr['U'], pr['D'])
    out['top20_overlap_US'] = len(topk(pr['U']) & topk(pr['S']))
    out['top20_dangling_S'] = len(topk(pr['S']) & dang)
    out['top20_dangling_U'] = len(topk(pr['U']) & dang)
    for m in 'USD':
        out[f'mass_dangling_{m}'] = sum(pr[m][i] for i in dang)
        out[f'total_{m}'] = sum(pr[m])
        out[f'mean_median_{m}'] = statistics.mean(pr[m])/statistics.median(pr[m])
    out['mass_ratio_SU'] = out['mass_dangling_S']/out['mass_dangling_U']
    out['spearman_indeg_U'] = spearman([float(x) for x in indeg], pr['U'])
    return out

def main():
    keys = None; rows = []
    for seed in range(8):
        r = run_one(seed=1000+seed); rows.append(r)
        print('seed', seed, {k: round(v, 4) for k, v in r.items()})
    print('SUMMARY mean +- sd over 8 seeds')
    for k in rows[0]:
        vals = [r[k] for r in rows]
        print(k, round(statistics.mean(vals), 4), '+-', round(statistics.pstdev(vals), 4),
              'min', round(min(vals), 4), 'max', round(max(vals), 4))

if __name__ == '__main__':
    main()
