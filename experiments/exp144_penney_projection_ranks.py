"""Exp144 (follow-up, Uncertainty146): rank disagreement between projections
of Penney patterns as length L grows. All patterns enumerated exactly:
  freq projection: all tied (2^-L)
  mean waiting: autocorrelation sum  sum_{k in A} 2^k
  median waiting: automaton DP over suffix states until survival < 1e-13
  race win prob: Conway leading numbers, P(A before B)=
      (BB-BA)/((AA-AB)+(BB-BA)) with XY = sum 2^(k-1) over overlaps
"""
import itertools, math, statistics, sys, time
from fractions import Fraction

def patterns(L):
    return [''.join(p) for p in itertools.product('HT', repeat=L)]

def autocorr(p):
    L = len(p)
    return [k for k in range(1, L+1) if p[:k] == p[L-k:]] if False else \
           [k for k in range(1, L+1) if p[L-k:] == p[:k] and (k == L or True)]

def mean_wait(p):
    # sum over borders incl. full length: 2^k for each k with suffix_k == prefix_k
    L = len(p)
    return sum(2**k for k in range(1, L+1) if p[L-k:] == p[:k])

def leading(x, y):
    # Conway: sum 2^(k-1) for k where suffix of x of length k == prefix of y
    L = len(x)
    return sum(2**(k-1) for k in range(1, L+1) if x[L-k:] == y[:k])

def race_prob(a, b):
    aa, ab, ba, bb = (leading(a, a), leading(a, b),
                      leading(b, a), leading(b, b))
    return Fraction(bb - ba, (aa - ab) + (bb - ba))

def median_wait(p):
    # state = length of longest prefix of p that is a suffix of history
    L = len(p)
    trans = []
    for state in range(L):
        row = []
        for c in 'HT':
            s = p[:state] + c
            k = min(L, len(s))
            while k > 0 and not s.endswith(p[:k]):
                k -= 1
            row.append(k)
        trans.append(row)
    dist = [0.0]*L; dist[0] = 1.0
    surv, t = 1.0, 0
    while surv > 0.5:
        new = [0.0]*L; absorbed = 0.0
        for state, prob in enumerate(dist):
            if prob == 0:
                continue
            for k in trans[state]:
                if k == L:
                    absorbed += prob/2
                else:
                    new[k] += prob/2
        dist = new; surv -= absorbed; t += 1
        if t > 100000:
            raise RuntimeError("median DP did not converge")
    return t

def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0]*len(vals); i = 0
    while i < len(order):
        j = i
        while j+1 < len(order) and vals[order[j+1]] == vals[order[i]]:
            j += 1
        avg = (i+j)/2 + 1
        for k in range(i, j+1):
            r[order[k]] = avg
        i = j+1
    return r

def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a-mx)*(b-my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a-mx)**2 for a in rx) * sum((b-my)**2 for b in ry))
    return num/den if den else float('nan')

def discordant(x, y):
    disc = conc = 0
    n = len(x)
    for i in range(n):
        for j in range(i+1, n):
            sx = (x[i] > x[j]) - (x[i] < x[j])
            sy = (y[i] > y[j]) - (y[i] < y[j])
            if sx and sy:
                if sx == sy:
                    conc += 1
                else:
                    disc += 1
    return disc/(disc+conc) if disc+conc else 0.0, disc, conc

def analyse(L):
    pats = patterns(L)
    mw = [mean_wait(p) for p in pats]
    med = [median_wait(p) for p in pats]
    # race matrix
    strength, best_resp = [], []
    for i, b in enumerate(pats):
        wins_against = [race_prob(a, b) for j, a in enumerate(pats) if j != i]
        best_resp.append(max(wins_against))
    for i, a in enumerate(pats):
        strength.append(float(statistics.fmean(
            [race_prob(a, b) for j, b in enumerate(pats) if j != i])))
    disc, nd, nc = discordant(mw, med)
    ratios = [m/w for m, w in zip(med, mw)]
    out = dict(
        L=L, n=len(pats), mw_min=min(mw), mw_max=max(mw),
        mw_ratio=max(mw)/min(mw), mw_distinct=len(set(mw)),
        disc_mean_med=disc, spear_mean_med=spearman(mw, med),
        best_resp_mean=float(statistics.fmean(best_resp)),
        best_resp_max=float(max(best_resp)),
        spear_mw_strength=spearman(mw, strength),
        disc_mw_strength=discordant(mw, [-s for s in strength])[0],
        med_mean_ratio_min=min(ratios), med_mean_ratio_max=max(ratios),
        strength_min=min(strength), strength_max=max(strength))
    print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                   for k, v in out.items()), flush=True)
    return out

if __name__ == "__main__":
    t0 = time.time()
    smoke = "--smoke" in sys.argv
    for L in ([3, 4] if smoke else [3, 4, 5, 6, 7]):
        analyse(L)
    print(f"elapsed={time.time()-t0:.1f}s")
