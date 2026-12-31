"""exp618: ブルウィップの緩和策と物理的クリップ (exp617系)。

同一需要 (平均100 sd10, seeds共通) で比較する:
- 情報共有: 全階層が原需要で予測。実効フィルタ (1+4a)D - 4a D_{t-p}, 分散比27.88。
- 予測窓 p=20 (a=0.2) の4階層連鎖: 分散比6.33 (単純複利4.80)。
- 指数平滑 alpha=0.2: 単一3.311、4階層134.6 (係数畳み込み、FFT畳み込みで実装)。
- 各階層で注文を0でクリップ: 平均と分散比がどうなるか (探索的)。
"""
import numpy as np

from exp617_bullwhip import A, P, K, N, SEEDS, WARM, echelon, chain, summarize


def es_coeffs(alpha=0.2, lead=4, terms=300):
    h = np.empty(terms)
    h[0] = 1 + lead * alpha
    j = np.arange(1, terms)
    h[1:] = -lead * alpha ** 2 * (1 - alpha) ** (j - 1)
    return h


def es_echelon(x, alpha=0.2, lead=4):
    h = es_coeffs(alpha, lead)
    nfft = 1 << int(np.ceil(np.log2(len(x) + len(h))))
    y = np.fft.irfft(np.fft.rfft(x - 100, nfft) * np.fft.rfft(h, nfft), nfft)
    return 100 + y[:len(x)]


def clipped_chain(demand, a=A, p=P, k=K):
    x = demand
    for _ in range(k):
        x = np.maximum(0.0, echelon(x, a, p))
    return x


def main():
    demands = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(617_000 + seed)
        demands.append(rng.normal(100, 10, N))

    shared = []
    for d in demands:
        y = (1 + K * A) * d.copy()
        y[P:] -= K * A * d[:-P]
        y[:P] -= K * A * d[:P]
        shared.append(y)
    summarize("shared-info k4", shared)

    summarize("p20 chain k4", [chain(d, a=0.2, p=20)[-1] for d in demands])
    summarize("ES alpha0.2 k1", [es_echelon(d) for d in demands])
    es4 = []
    for d in demands:
        x = d
        for _ in range(K):
            x = es_echelon(x)
        es4.append(x)
    summarize("ES alpha0.2 k4", es4)
    summarize("clipped-each k4", [clipped_chain(d) for d in demands])
    summarize("clipped-final-only k4",
              [np.maximum(0.0, chain(d)[-1]) for d in demands])


if __name__ == "__main__":
    main()
