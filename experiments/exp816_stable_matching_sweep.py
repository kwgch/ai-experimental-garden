"""exp816: stable matching sweep: n scaling, correlated preferences,
incomplete/truncated lists. Follow-up to exp815.

Correlated preferences: score = rho*common + (1-rho)*idiosyncratic,
common/idiosyncratic Uniform(0,1), lower is better. rho=1 means every
proposer has the identical list.
"""
import math, random, statistics as st
import importlib.util, pathlib

_spec = importlib.util.spec_from_file_location(
    "exp815", pathlib.Path(__file__).with_name("exp815_stable_matching.py"))
_exp815 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_exp815)
gs_lazy = _exp815.gs_lazy


def gs_correlated_proposers(n, rho, rng):
    """Proposers have correlated lists; receivers iid. Returns
    (mean proposer rank, mean receiver rank) for one instance."""
    common = [rng.random() for _ in range(n)]
    men_prefs = []
    for _ in range(n):
        scores = [rho * common[w] + (1 - rho) * rng.random() for w in range(n)]
        men_prefs.append(sorted(range(n), key=lambda w: scores[w]))
    next_idx = [0] * n
    partner_of_woman = [-1] * n
    score_of_woman = [None] * n
    free = list(range(n))
    while free:
        m = free.pop()
        w = men_prefs[m][next_idx[m]]; next_idx[m] += 1
        score = rng.random()
        cur = partner_of_woman[w]
        if cur == -1 or score < score_of_woman[w]:
            partner_of_woman[w] = m; score_of_woman[w] = score
            if cur != -1:
                free.append(cur)
        else:
            free.append(m)
    men_ranks = [next_idx[m] for m in range(n)]
    women_ranks = [1 + rng.binomialvariate(n - 1, score_of_woman[w])
                   for w in range(n)]
    return st.mean(men_ranks), st.mean(women_ranks), men_ranks


def gs_correlated_receivers(n, rho, rng):
    """Receivers have correlated lists (common popularity of proposers);
    proposers iid. Receiver mean rank is the exact conditional expectation
    1+sum P(other score < partner score)."""
    common = [rng.random() for _ in range(n)]  # popularity of each man
    proposed = [set() for _ in range(n)]
    nprop = [0] * n
    partner_of_woman = [-1] * n
    score_of_woman = [None] * n
    free = list(range(n))
    while free:
        m = free.pop()
        while True:
            w = rng.randrange(n)
            if w not in proposed[m]:
                break
        proposed[m].add(w); nprop[m] += 1
        score = rho * common[m] + (1 - rho) * rng.random()
        cur = partner_of_woman[w]
        if cur == -1 or score < score_of_woman[w]:
            partner_of_woman[w] = m; score_of_woman[w] = score
            if cur != -1:
                free.append(cur)
        else:
            free.append(m)
    women_expected_ranks = []
    for w in range(n):
        s = score_of_woman[w]; partner = partner_of_woman[w]
        exp_rank = 1.0
        for m in range(n):
            if m == partner:
                continue
            # P(rho*common[m] + (1-rho)*U < s)
            if rho >= 1:
                p = 1.0 if common[m] < s else 0.0
            else:
                p = min(1.0, max(0.0, (s - rho * common[m]) / (1 - rho)))
            exp_rank += p
        women_expected_ranks.append(exp_rank)
    return st.mean(nprop), st.mean(women_expected_ranks)


def summarise(name, xs):
    print(f"{name} mean={st.mean(xs):.4f} median={st.median(xs):.4f} "
          f"sd={st.pstdev(xs):.4f} se={st.pstdev(xs)/len(xs)**0.5:.4f}")


def main():
    rng = random.Random(816)
    # n scaling
    points = []
    for n, reps in [(10, 20000), (30, 20000), (300, 5000), (1000, 2000)]:
        inst_men, inst_women = [], []
        for _ in range(reps):
            mr, wr, _, _ = gs_lazy(n, rng)
            inst_men.append(st.mean(mr)); inst_women.append(st.mean(wr))
        print(f"-- n={n} reps={reps} ln_n={math.log(n):.4f}")
        summarise("proposer_mean_rank", inst_men)
        summarise("receiver_mean_rank", inst_women)
        print(f"receiver*ln_n/n={st.mean(inst_women)*math.log(n)/n:.4f}")
        points.append((math.log(n), st.mean(inst_men)))
    # least squares slope of proposer mean rank vs ln n
    mx = st.mean(p[0] for p in points); my = st.mean(p[1] for p in points)
    slope = (sum((x-mx)*(y-my) for x, y in points)
             / sum((x-mx)**2 for x, y in points))
    print(f"slope_proposer_vs_ln_n={slope:.4f} intercept={my-slope*mx:.4f}")

    # correlated proposer preferences
    for rho in (0.0, 0.3, 0.6, 0.9):
        reps = 1000
        ms, ws = [], []
        for _ in range(reps):
            a, b, _ = gs_correlated_proposers(100, rho, rng)
            ms.append(a); ws.append(b)
        print(f"-- proposer correlation rho={rho} n=100 reps={reps}")
        summarise("proposer_mean_rank", ms)
        summarise("receiver_mean_rank", ws)

    # correlated receiver preferences
    reps = 1000
    ms, ws = [], []
    for _ in range(reps):
        a, b = gs_correlated_receivers(100, 0.9, rng)
        ms.append(a); ws.append(b)
    print(f"-- receiver correlation rho=0.9 n=100 reps={reps}")
    summarise("proposer_mean_rank", ms)
    summarise("receiver_mean_rank_expected", ws)

    # incomplete lists: top 10 only
    reps = 20000
    unmatched = []
    for _ in range(reps):
        _, _, _, matched = gs_lazy(100, rng, max_proposals=10)
        unmatched.append(1 - matched / 100)
    print(f"-- incomplete top10 n=100 reps={reps}")
    summarise("unmatched_proposer_frac", unmatched)

    # truncated to first choice only
    matched_frac = []
    for _ in range(reps):
        _, _, _, matched = gs_lazy(100, rng, max_proposals=1)
        matched_frac.append(matched / 100)
    print(f"-- truncated top1 n=100 reps={reps}")
    summarise("matched_frac", matched_frac)


if __name__ == "__main__":
    main()
