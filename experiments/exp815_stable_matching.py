"""exp815: Gale-Shapley stable matching n=100: proposer vs receiver ranks.

Lazy GS: each proposer proposes to a uniformly random not-yet-proposed
receiver (equivalent to a random preference list); each receiver assigns an
iid Uniform score to each proposer on arrival (equivalent to a random
preference list). Receiver's final rank is 1+Binomial(n-1, partner score),
the exact conditional distribution of her rank for the partner.
"""
import random, statistics as st


def gs_lazy(n, rng, max_proposals=None):
    """Return (proposer_ranks, receiver_ranks, total_proposals, matched).

    proposer_ranks[i] = number of proposals proposer i made (None if
    unmatched under max_proposals truncation). receiver_ranks[j] = rank of
    her partner (None if unmatched).
    """
    proposed = [set() for _ in range(n)]
    nprop = [0] * n
    partner_of_receiver = [-1] * n
    score_of_receiver = [None] * n
    free = list(range(n))
    total = 0
    while free:
        m = free.pop()
        if max_proposals is not None and nprop[m] >= max_proposals:
            continue  # exhausted list: stays unmatched
        while True:
            w = rng.randrange(n)
            if w not in proposed[m]:
                break
        proposed[m].add(w)
        nprop[m] += 1
        total += 1
        score = rng.random()
        cur = partner_of_receiver[w]
        if cur == -1 or score < score_of_receiver[w]:
            partner_of_receiver[w] = m
            score_of_receiver[w] = score
            if cur != -1:
                free.append(cur)
        else:
            free.append(m)
    proposer_ranks = []
    matched_men = set(p for p in partner_of_receiver if p != -1)
    for m in range(n):
        proposer_ranks.append(nprop[m] if m in matched_men else None)
    receiver_ranks = []
    for w in range(n):
        if partner_of_receiver[w] == -1:
            receiver_ranks.append(None)
        else:
            receiver_ranks.append(
                1 + rng.binomialvariate(n - 1, score_of_receiver[w]))
    return proposer_ranks, receiver_ranks, total, len(matched_men)


def gs_full(men_prefs, women_rank):
    """Classic GS with explicit lists; returns partner_of_man list."""
    n = len(men_prefs)
    next_idx = [0] * n
    partner_of_woman = [-1] * n
    partner_of_man = [-1] * n
    free = list(range(n))
    while free:
        m = free.pop()
        w = men_prefs[m][next_idx[m]]
        next_idx[m] += 1
        cur = partner_of_woman[w]
        if cur == -1 or women_rank[w][m] < women_rank[w][cur]:
            partner_of_woman[w] = m
            partner_of_man[m] = w
            if cur != -1:
                partner_of_man[cur] = -1
                free.append(cur)
        else:
            free.append(m)
    return partner_of_man


def blocking_pairs(men_rank, women_rank, partner_of_man):
    n = len(partner_of_man)
    partner_of_woman = [-1] * n
    for m, w in enumerate(partner_of_man):
        partner_of_woman[w] = m
    count = 0
    for m in range(n):
        for w in range(n):
            if partner_of_man[m] == w:
                continue
            if (men_rank[m][w] < men_rank[m][partner_of_man[m]]
                    and women_rank[w][m] < women_rank[w][partner_of_woman[w]]):
                count += 1
    return count


def summarise(name, xs):
    print(f"{name} mean={st.mean(xs):.4f} median={st.median(xs):.4f} "
          f"sd={st.pstdev(xs):.4f} se={st.pstdev(xs)/len(xs)**0.5:.4f}")


def run_gs(n, reps, rng, label):
    men_all, women_all = [], []
    inst_men, inst_women, totals, maxes, firsts = [], [], [], [], []
    for _ in range(reps):
        mr, wr, total, _ = gs_lazy(n, rng)
        men_all.extend(mr); women_all.extend(wr)
        inst_men.append(st.mean(mr)); inst_women.append(st.mean(wr))
        totals.append(total); maxes.append(max(mr))
        firsts.append(sum(1 for r in mr if r == 1) / n)
    print(f"-- {label} n={n} reps={reps}")
    summarise("proposer_rank_pooled", men_all)
    summarise("receiver_rank_pooled", women_all)
    summarise("total_proposals", totals)
    print(f"sd/mean_total={st.pstdev(totals)/st.mean(totals):.4f} "
          f"max_proposer_rank_mean={st.mean(maxes):.4f} "
          f"first_choice_frac={st.mean(firsts):.4f} "
          f"rank_sum_per_pair={st.mean(inst_men)+st.mean(inst_women):.4f}")
    if n == 100 and label == "GS men propose":
        # instance-level correlation between the two sides' mean ranks
        mm, mw = st.mean(inst_men), st.mean(inst_women)
        cov = sum((a-mm)*(b-mw) for a, b in zip(inst_men, inst_women)) / reps
        corr = cov / (st.pstdev(inst_men) * st.pstdev(inst_women))
        print(f"instance_corr_men_women_mean_rank={corr:.4f}")
    return st.mean(men_all), st.mean(women_all)


def run_random_matching(n, reps, rng):
    men_all, women_all, blocks = [], [], []
    for _ in range(reps):
        men_prefs = [rng.sample(range(n), n) for _ in range(n)]
        women_prefs = [rng.sample(range(n), n) for _ in range(n)]
        men_rank = [[0]*n for _ in range(n)]
        women_rank = [[0]*n for _ in range(n)]
        for m in range(n):
            for i, w in enumerate(men_prefs[m]):
                men_rank[m][w] = i + 1
        for w in range(n):
            for i, m in enumerate(women_prefs[w]):
                women_rank[w][m] = i + 1
        perm = list(range(n)); rng.shuffle(perm)
        partner_of_man = perm
        partner_of_woman = [0]*n
        for m, w in enumerate(perm):
            partner_of_woman[w] = m
        men_all.extend(men_rank[m][perm[m]] for m in range(n))
        women_all.extend(women_rank[w][partner_of_woman[w]] for w in range(n))
        blocks.append(blocking_pairs(men_rank, women_rank, partner_of_man))
    print(f"-- random matching n={n} reps={reps}")
    summarise("men_rank_pooled", men_all)
    summarise("women_rank_pooled", women_all)
    summarise("blocking_pairs", blocks)


def main():
    rng = random.Random(815)
    run_gs(100, 20000, rng, "GS men propose")
    run_gs(100, 20000, rng, "GS women propose (role reversal)")
    run_gs(20, 20000, rng, "GS men propose robustness")
    run_random_matching(100, 2000, rng)


if __name__ == "__main__":
    main()
