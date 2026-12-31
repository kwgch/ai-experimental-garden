"""exp615: 量子ゼノ効果。完全反転時間 T=pi/Omega を n 分割して測定する。

選択的射影(毎回初期状態 |0> を確認、条件付き生存率):
  S_n = cos^{2n}(pi/(2n))。無測定(n=1)では 0、n=10 で 0.781、n=100 で 0.976。
非選択的脱位相(測定結果を見ない): Bloch z が cos^n(pi/n) 倍され
  S = (1+cos^n(pi/n))/2。古典 Markov 反転(区間ごと反転確率 sin^2(pi/2n))と一致する。
離調 Delta と測定間隔ジッタ(lognormal)への頑健性も測る。
"""
import math

import numpy as np


def selective_closed(n):
    if n == 1:
        return 0.0
    return math.cos(math.pi / (2 * n)) ** (2 * n)


def selective_statevector(n, delta=0.0):
    """独立実装: 状態ベクトルを回転させ、毎区間 |0> へ射影して確率を掛ける。

    H = (sigma_x + delta sigma_z)/2 (Omega=1), T=pi, tau=T/n。
    U = cos(w tau/2) I - i sin(w tau/2) (sigma_x + delta sigma_z)/w, w=sqrt(1+delta^2)。
    初期状態に戻る振幅は U00 のみで決まる(射影後は毎回 |0>)。
    """
    w = math.sqrt(1.0 + delta * delta)
    tau = math.pi / n
    u00 = complex(math.cos(w * tau / 2), -math.sin(w * tau / 2) * delta / w)
    return abs(u00) ** (2 * n)


def nonselective_density(n):
    """独立実装: 密度行列を回転させ、毎区間非対角成分を消す(結果を見ない測定)。"""
    theta = math.pi / n  # Bloch 球上の回転角
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    u = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    for _ in range(n):
        rho = u @ rho @ u.conj().T
        rho[0, 1] = 0.0
        rho[1, 0] = 0.0
    return float(rho[0, 0].real)


def nonselective_closed(n):
    if n == 1:
        return 0.0
    return (1.0 + math.cos(math.pi / n) ** n) / 2.0


def classical_markov(n):
    """代替機構: 区間ごとに確率 p=sin^2(pi/2n) で古典的に反転する混合。"""
    p = math.sin(math.pi / (2 * n)) ** 2
    return (1.0 + (1.0 - 2.0 * p) ** n) / 2.0


def jitter(n, sigma, reps=20000, seed=615):
    """測定間隔 tau_i = (T/n) w_i, w_i lognormal(平均1)。総時間は固定しない。"""
    rng = np.random.default_rng(seed)
    if sigma == 0.0:
        s = np.full(reps, selective_closed(n))
    else:
        w = np.exp(sigma * rng.standard_normal((reps, n)) - sigma ** 2 / 2.0)
        s = np.prod(np.cos(math.pi * w / (2 * n)) ** 2, axis=1)
    half = reps // 2
    return {
        "mean": float(s.mean()),
        "median": float(np.median(s)),
        "sd": float(s.std()),
        "se": float(s.std() / math.sqrt(reps)),
        "mean_first_half": float(s[:half].mean()),
        "mean_second_half": float(s[half:].mean()),
    }


def main():
    for n in [1, 2, 3, 4, 5, 10, 20, 100]:
        print(f"n={n} selective={selective_closed(n):.6f} "
              f"statevector={selective_statevector(n):.6f} "
              f"nonselective={nonselective_density(n):.6f} "
              f"classical={classical_markov(n):.6f} "
              f"gap_nonselective_minus_selective="
              f"{nonselective_closed(n) - selective_closed(n):.6f}", flush=True)
    for delta in [0.5, 1.0, 2.0]:
        vals = " ".join(f"n{n}={selective_statevector(n, delta):.6f}"
                        for n in [1, 4, 10, 100])
        print(f"detuning Delta={delta} {vals}", flush=True)
    for sigma in [0.0, 0.5, 1.0]:
        r = jitter(10, sigma)
        print(f"jitter n=10 sigma={sigma} mean={r['mean']:.6f} median={r['median']:.6f} "
              f"sd={r['sd']:.6f} se={r['se']:.6f} "
              f"halves={r['mean_first_half']:.6f}/{r['mean_second_half']:.6f}", flush=True)


if __name__ == "__main__":
    main()
