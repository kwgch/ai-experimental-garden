"""exp663: revenue equivalence is flat only in the mean (transfer I x K).

n=5 iid Uniform[0,1] private values.
  second-price revenue = 2nd highest value
  first-price bid b(v)=(n-1)/n v, revenue = b(max)
  all-pay bid b(v)=(n-1)/n v^n, revenue = sum of bids
Risk aversion u(w)=w^alpha: first-price bid coeff (n-1)/(n-1+alpha).
Robustness: values Beta(2,1) (sqrt of uniform), first-price bid 8v/9.
Alternative mechanism: truthful bidding in first-price (revenue = max).
"""
import random
import statistics as st

N = 5
REPS = 200_000


def summarize(name, xs):
    xs_sorted = sorted(xs)
    mean = st.fmean(xs)
    sd = st.pstdev(xs)
    med = xs_sorted[len(xs) // 2]
    print(f"{name}: mean={mean:.4f} median={med:.4f} sd={sd:.4f} "
          f"se_mean={sd / len(xs) ** 0.5:.4f}")
    return mean, med, sd


def main():
    rng = random.Random(663)
    rev_sp, rev_fp, rev_ap = [], [], []
    sur_sp, sur_fp, sur_ap = [], [], []
    loser_ap = []
    rev_fp_ra = []      # risk aversion alpha=0.5
    rev_truthful = []
    coeff = (N - 1) / N
    coeff_ra = (N - 1) / (N - 1 + 0.5)
    for _ in range(REPS):
        vals = [rng.random() for _ in range(N)]
        srt = sorted(vals, reverse=True)
        top, second = srt[0], srt[1]
        bids_ap = [coeff * v ** N for v in vals]
        rev_sp.append(second)
        rev_fp.append(coeff * top)
        rev_ap.append(sum(bids_ap))
        sur_sp.append(top - second)
        sur_fp.append(top - coeff * top)
        sur_ap.append(top - coeff * top ** N)
        loser_ap.append(sum(bids_ap) - coeff * top ** N)
        rev_fp_ra.append(coeff_ra * top)
        rev_truthful.append(top)

    summarize("rev_second_price", rev_sp)
    summarize("rev_first_price", rev_fp)
    summarize("rev_all_pay", rev_ap)
    for name, xs in [("second", rev_sp), ("first", rev_fp), ("allpay", rev_ap)]:
        print(f"P(rev>0.8)_{name}={sum(1 for x in xs if x > 0.8) / len(xs):.4f}")
    summarize("winner_surplus_second", sur_sp)
    summarize("winner_surplus_first", sur_fp)
    summarize("winner_surplus_allpay", sur_ap)
    print(f"loser_payments_allpay_mean={st.fmean(loser_ap):.4f} "
          f"share_of_revenue={st.fmean(loser_ap) / st.fmean(rev_ap):.4f}")
    summarize("rev_first_risk_averse_alpha0.5", rev_fp_ra)
    summarize("rev_first_truthful_alternative", rev_truthful)

    # Robustness: Beta(2,1) values
    rev_sp_b, rev_fp_b = [], []
    for _ in range(REPS):
        vals = [rng.random() ** 0.5 for _ in range(N)]
        srt = sorted(vals, reverse=True)
        rev_sp_b.append(srt[1])
        rev_fp_b.append((8 / 9) * srt[0])
    summarize("rev_second_beta21", rev_sp_b)
    summarize("rev_first_beta21", rev_fp_b)


if __name__ == "__main__":
    main()
