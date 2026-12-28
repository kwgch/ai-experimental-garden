"""exp351: linear probing vs Robin Hood vs quadratic vs chaining.
m slots, n=alpha*m keys, uniform hashes. Probes = displacement+1.
Theory (Knuth): successful 0.5(1+1/(1-a)), unsuccessful 0.5(1+1/(1-a)^2);
uniform probing succ ln(1/(1-a))/a, unsucc 1/(1-a); chaining succ 1+a/2.
Centre check: m, alpha, reps; mean/median/sd/max of displacement separated
(cluster tail makes mean >> median); seed-to-seed sd of headline mean.
Robustness: hashes restricted to multiples of 16 (effective load x16).
"""
import math, random
from statistics import mean, median, pstdev

def build_linear(hashes, m, robin=False):
    table = [None]*m  # (hash, displacement)
    disps = []
    for h in hashes:
        pos, d, cur_h, cur_d = h, 0, h, 0
        while True:
            if table[pos] is None:
                table[pos] = (cur_h, cur_d); break
            if robin and table[pos][1] < cur_d:
                table[pos], cur_h, cur_d = (cur_h, cur_d), table[pos][0], table[pos][1]
            pos = (pos+1) % m; cur_d += 1
    return table

def displacements(table):
    return [d for _, d in table if d is not None] if False else [v[1] for v in table if v is not None]

def unsuccessful_linear(table, m, rng, trials=4000):
    occ = [v is not None for v in table]; tot = 0
    for _ in range(trials):
        pos = rng.randrange(m); p = 1
        while occ[pos]:
            pos = (pos+1) % m; p += 1
        tot += p
    return tot/trials

def build_quad(hashes, m):
    occ = [False]*m; probes = []
    for h in hashes:
        for i in range(m):
            pos = (h + i*i) % m
            if not occ[pos]:
                occ[pos] = True; probes.append(i+1); break
        else:
            probes.append(m)
    return occ, probes

def unsuccessful_quad(occ, m, rng, trials=4000):
    tot = 0
    for _ in range(trials):
        h = rng.randrange(m); p = m
        for i in range(m):
            if not occ[(h+i*i) % m]:
                p = i+1; break
        tot += p
    return tot/trials

def chaining(hashes, m):
    chains = [0]*m; succ = []
    for h in hashes:
        succ.append(chains[h]+1); chains[h] += 1
    return mean(succ), mean(chains)  # unsucc comparisons = chain length avg = alpha

def run(scale=1.0):
    m = 16384 if scale >= 1 else 2048
    reps = 30 if scale >= 1 else 5
    for alpha in (0.5, 0.9, 0.95):
        n = int(alpha*m)
        succ_means, unsuccs, meds, maxs, sds = [], [], [], [], []
        rh_means, rh_sds, rh_maxs = [], [], []
        q_succ, q_unsucc = [], []
        ch_succ = []
        for r in range(reps):
            rng = random.Random(351000+r)
            hashes = [rng.randrange(m) for _ in range(n)]
            t = build_linear(hashes, m); d = displacements(t)
            succ_means.append(mean(d)+1); meds.append(median(d)); maxs.append(max(d)); sds.append(pstdev(d))
            unsuccs.append(unsuccessful_linear(t, m, rng))
            tr = build_linear(hashes, m, robin=True); dr = displacements(tr)
            rh_means.append(mean(dr)); rh_sds.append(pstdev(dr)); rh_maxs.append(max(dr))
            if alpha <= 0.9:
                occ, qp = build_quad(hashes, m)
                q_succ.append(mean(qp)); q_unsucc.append(unsuccessful_quad(occ, m, rng))
            ch_succ.append(chaining(hashes, m)[0])
        print(f"alpha={alpha} m={m} n={n} reps={reps}")
        print(f"  linear succ mean={mean(succ_means):.4f} seed_sd={pstdev(succ_means):.4f} "
              f"theory={0.5*(1+1/(1-alpha)):.3f} unsucc={mean(unsuccs):.3f} theory={0.5*(1+1/(1-alpha)**2):.3f} "
              f"ratio={mean(succ_means)/mean(unsuccs):.4f}")
        print(f"  disp median={mean(meds):.2f} sd={mean(sds):.3f} max_mean={mean(maxs):.1f} max_max={max(maxs)}")
        print(f"  robinhood mean_disp={mean(rh_means):.4f} vs linear {mean(succ_means)-1:.4f} "
              f"sd={mean(rh_sds):.3f} sd_ratio={mean(rh_sds)/mean(sds):.3f} max_mean={mean(rh_maxs):.1f} max_ratio={mean(rh_maxs)/mean(maxs):.3f}")
        if q_succ:
            print(f"  quad succ={mean(q_succ):.4f} unsucc={mean(q_unsucc):.3f} uniform_theory={math.log(1/(1-alpha))/alpha:.3f}/{1/(1-alpha):.3f}")
        print(f"  chaining succ={mean(ch_succ):.4f} theory={1+alpha/2:.3f} unsucc={alpha}")
    # robustness: hashes multiples of 16, alpha=0.5 nominal
    alpha = 0.5; n = int(alpha*m); vals = []
    for r in range(reps):
        rng = random.Random(352000+r)
        hashes = [16*rng.randrange(m//16) for _ in range(n)]
        d = displacements(build_linear(hashes, m)); vals.append(mean(d)+1)
    print(f"biased hash x16 alpha=0.5 succ mean={mean(vals):.3f} seed_sd={pstdev(vals):.3f} ratio_vs_uniform={mean(vals)/1.5:.2f}")

if __name__ == "__main__":
    import sys
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
