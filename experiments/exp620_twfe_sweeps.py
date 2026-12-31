"""exp620 追試: TWFE負重みの掃引 (exp619系).

成長g・never群シェアs・clean集計の識別範囲・コホート間異質性のみの場合。
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from exp619_twfe_negative_weights import twfe, treated, cells, did_2x2


def main():
    shares = {"E": 0.5, "L": 0.5}
    for g in [1, 2, 3, 4, 6, 10]:
        tau = {("E", 2): 1.0, ("E", 3): 2.0, ("E", 4): float(g), ("L", 4): 1.0}
        beta, _ = twfe(shares, tau)
        print(f"growth g={g} beta={beta:.4f} meanATT={statistics.mean(tau.values()):.4f}")

    for s in [0.0, 0.05, 0.1, 1/7, 0.2, 1/3, 0.5]:
        if s == 0.0:
            sh = {"E": 0.5, "L": 0.5}
        else:
            sh = {"E": (1 - s) / 2, "L": (1 - s) / 2, "N": s}
        tau = {("E", 2): 1.0, ("E", 3): 2.0, ("E", 4): 6.0, ("L", 4): 1.0}
        beta, w = twfe(sh, tau)
        print(f"never_share s={s:.4f} beta={beta:.4f} wE4={w['E',4]:+.4f}")

    # clean集計: 未導入群を対照にできるセルだけ
    tau = {("E", 2): 1.0, ("E", 3): 2.0, ("E", 4): 6.0, ("L", 4): 1.0}
    Y = {c: tau.get(c, 0.0) * treated(*c) for c in cells(shares)}
    att_e2 = did_2x2(Y, "E", "L", 1, 2)   # Lはt2で未導入
    att_e3 = did_2x2(Y, "E", "L", 1, 3)   # Lはt3で未導入
    print(f"clean ATT_E2={att_e2:.4f} ATT_E3={att_e3:.4f} "
          f"mean_identified={(att_e2+att_e3)/2:.4f} unidentified=E4,L4")
    shares_n = {"E": 1/3, "L": 1/3, "N": 1/3}
    Yn = {c: tau.get(c, 0.0) * treated(*c) for c in cells(shares_n)}
    clean_all = [did_2x2(Yn, "E", "N", 1, 2), did_2x2(Yn, "E", "N", 1, 3),
                 did_2x2(Yn, "E", "N", 1, 4), did_2x2(Yn, "L", "N", 3, 4)]
    print(f"clean_with_never cells={[round(v,4) for v in clean_all]} "
          f"mean={statistics.mean(clean_all):.4f}")

    # コホート間異質性のみ(時間方向は一定)
    tau_het = {("E", 2): 2.0, ("E", 3): 2.0, ("E", 4): 2.0, ("L", 4): 1.0}
    beta, _ = twfe(shares, tau_het)
    print(f"cohort_het_only beta={beta:.4f} meanATT={statistics.mean(tau_het.values()):.4f}")


if __name__ == "__main__":
    main()
