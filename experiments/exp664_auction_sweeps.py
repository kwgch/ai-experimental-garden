"""exp664: n-sweep and risk-aversion sweep for auction formats (exp663系)."""
import random
import statistics as st

REPS = 200_000


def run_n(rng, n):
    coeff = (n - 1) / n
    rev_sp, rev_fp, rev_ap = [], [], []
    for _ in range(REPS):
        vals = [rng.random() for _ in range(n)]
        srt = sorted(vals, reverse=True)
        rev_sp.append(srt[1])
        rev_fp.append(coeff * srt[0])
        rev_ap.append(sum(coeff * v ** n for v in vals))
    def stats(xs):
        return st.fmean(xs), sorted(xs)[len(xs) // 2], st.pstdev(xs)
    m_sp, med_sp, sd_sp = stats(rev_sp)
    m_fp, med_fp, sd_fp = stats(rev_fp)
    m_ap, med_ap, sd_ap = stats(rev_ap)
    print(f"n={n}: mean_sp={m_sp:.4f} mean_fp={m_fp:.4f} mean_ap={m_ap:.4f} "
          f"median_sp={med_sp:.4f} median_fp={med_fp:.4f} median_ap={med_ap:.4f} "
          f"sd_sp={sd_sp:.4f} sd_fp={sd_fp:.4f} sd_ap={sd_ap:.4f} "
          f"sd_ratio_ap_sp={sd_ap / sd_sp:.3f} sd_ratio_sp_fp={sd_sp / sd_fp:.3f}")


def main():
    rng = random.Random(664)
    for n in (2, 3, 5, 10, 20):
        run_n(rng, n)
    # risk aversion sweep, n=5 first-price
    n = 5
    tops = [max(rng.random() for _ in range(n)) for _ in range(REPS)]
    for alpha in (0.25, 0.5, 1.0, 2.0):
        coeff = (n - 1) / (n - 1 + alpha)
        rev = [coeff * t for t in tops]
        print(f"alpha={alpha}: coeff={coeff:.4f} mean_rev_first={st.fmean(rev):.4f} "
              f"median={sorted(rev)[len(rev) // 2]:.4f} sd={st.pstdev(rev):.4f}")


if __name__ == "__main__":
    main()
