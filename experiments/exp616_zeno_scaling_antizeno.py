"""exp616 追試: ゼノ不足のスケーリング、測定軸傾斜、弱測定、反ゼノ。

- 不足 1-S_n ~ (pi^2/4)/n。
- 測定軸を phi 傾けて射影し続けると凍結先は初期状態でなく測定軸の状態で、
  生存率は cos^2(phi/2) に頭打ちする。
- 弱い脱位相 eta は eta*n で効き、eta=c/n に非自明な連続極限が残る
  (脱位相率 gamma=c/pi の減衰振動)。
- 浴スペクトル J(w) が離調 Lorentzian のとき、有効崩壊率
  Gamma(tau) = 2pi int J(w) (tau/2pi) sinc^2(w tau/2) dw は中間 tau で
  自然率 Gamma0=2pi J(0) を上回る(反ゼノ)。平坦な浴では tau に依らない。
  これは弱結合・繰り返し射影の有効率模型で、厳密な浴動力学ではない。
"""
import math

import numpy as np


def selective_closed(n):
    if n == 1:
        return 0.0
    return math.cos(math.pi / (2 * n)) ** (2 * n)


def deficit_slope(ns):
    xs = np.log(np.array(ns, dtype=float))
    ys = np.log(np.array([1.0 - selective_closed(n) for n in ns]))
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)


def tilt_closed(n, phi):
    """測定軸 phi(初期状態から Bloch 角 phi)へ毎区間射影し、最後に |0> を測る。"""
    theta = math.pi / n
    amp2 = math.cos(theta / 2) ** 2 + (math.sin(theta / 2) * math.sin(phi)) ** 2
    return amp2 ** n * math.cos(phi / 2) ** 2


def tilt_statevector(n, phi):
    """独立実装: 傾斜状態ベクトルで射影確率を毎区間計算する。"""
    psi_phi = np.array([math.cos(phi / 2), math.sin(phi / 2)], dtype=complex)
    theta = math.pi / n
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    u = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    prob = 1.0
    for _ in range(n):
        amp = np.vdot(psi_phi, u @ psi_phi)
        prob *= abs(amp) ** 2
    return float(prob * abs(psi_phi[0]) ** 2)


def weak_dephasing(n, eta):
    """Bloch ベクトル: x 軸回転 theta=pi/n の後、y 成分を (1-eta) 倍する。"""
    y, z = 0.0, 1.0
    theta = math.pi / n
    ct, st = math.cos(theta), math.sin(theta)
    for _ in range(n):
        y, z = y * ct - z * st, y * st + z * ct
        y *= (1.0 - eta)
    return (1.0 + z) / 2.0


def weak_continuum(c, steps=200000):
    """eta=c/n の連続極限: dy/dt=-z-gamma y, dz/dt=y, gamma=c/pi, t in [0,pi]。RK4。"""
    gamma = c / math.pi
    y, z = 0.0, 1.0
    dt = math.pi / steps

    def f(y, z):
        return -z - gamma * y, y

    for _ in range(steps):
        k1y, k1z = f(y, z)
        k2y, k2z = f(y + dt / 2 * k1y, z + dt / 2 * k1z)
        k3y, k3z = f(y + dt / 2 * k2y, z + dt / 2 * k2z)
        k4y, k4z = f(y + dt * k3y, z + dt * k3z)
        y += dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        z += dt / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
    return (1.0 + z) / 2.0


def gamma_tau(tau, d=5.0, lam=1.0, a=0.5, h=0.002):
    """Lorentzian 浴 J(w)=a*(lam/pi)/((w-d)^2+lam^2) の有効崩壊率。Simpson。"""
    w = np.arange(-80.0, 90.0 + h, h)
    j = a * (lam / math.pi) / ((w - d) ** 2 + lam ** 2)
    x = w * tau / 2.0
    sinc = np.where(np.abs(x) < 1e-12, 1.0, np.sin(x) / np.where(x == 0, 1.0, x))
    kernel = tau / (2.0 * math.pi) * sinc ** 2
    integrand = j * kernel
    integral = h / 3.0 * (integrand[0] + integrand[-1]
                          + 4.0 * integrand[1:-1:2].sum()
                          + 2.0 * integrand[2:-2:2].sum())
    return float(2.0 * math.pi * integral)


def gamma_flat(tau, j0, h=0.01, xmax=2000.0):
    """平坦な浴 J=j0: Gamma=2pi j0 int sinc^2(x)/pi dx (x=w tau/2)。数値積分。"""
    x = np.arange(-xmax, xmax + h, h)
    sinc = np.where(np.abs(x) < 1e-12, 1.0, np.sin(x) / np.where(x == 0, 1.0, x))
    integrand = sinc ** 2 / math.pi
    integral = h / 3.0 * (integrand[0] + integrand[-1]
                          + 4.0 * integrand[1:-1:2].sum()
                          + 2.0 * integrand[2:-2:2].sum())
    return float(2.0 * math.pi * j0 * integral)


def main():
    for n in [10, 20, 40, 80, 100, 160]:
        deficit = 1.0 - selective_closed(n)
        print(f"deficit n={n} 1-S={deficit:.6f} (1-S)*n={deficit * n:.6f}", flush=True)
    print(f"deficit log-log slope n=40..160: {deficit_slope([40, 80, 160]):.6f} "
          f"theory pi^2/4={math.pi ** 2 / 4:.6f}", flush=True)
    for phi in [0.2, 0.5, 1.0]:
        vals = " ".join(f"n{n}={tilt_closed(n, phi):.6f}" for n in [4, 10, 100, 1000])
        print(f"tilt phi={phi} {vals} plateau={math.cos(phi / 2) ** 2:.6f} "
              f"statevector_n100={tilt_statevector(100, phi):.6f}", flush=True)
    for eta in [0.0, 0.01, 0.1, 0.5, 1.0]:
        print(f"weak eta={eta} n10={weak_dephasing(10, eta):.6f} "
              f"n100={weak_dephasing(100, eta):.6f}", flush=True)
    for c in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        print(f"weak scaling c={c} n100={weak_dephasing(100, c / 100):.6f} "
              f"n1000={weak_dephasing(1000, c / 1000):.6f} "
              f"continuum={weak_continuum(c):.6f}", flush=True)
    gamma0 = 1.0 / 26.0  # d=5, lam=1, a=0.5: 2pi J(0)
    for tau in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        g = gamma_tau(tau)
        print(f"antizeno d=5 tau={tau} Gamma={g:.6f} ratio_to_Gamma0={g / gamma0:.4f}",
              flush=True)
    for d in [0.0, 2.0, 10.0]:
        g0 = 2.0 * math.pi * 0.5 * (1.0 / math.pi) / (d ** 2 + 1.0)
        vals = " ".join(f"tau{tau}={gamma_tau(tau, d=d):.6f}"
                        for tau in [0.1, 0.5, 1.0, 2.0, 5.0])
        print(f"antizeno robustness d={d} Gamma0={g0:.6f} {vals}", flush=True)
    j0 = 0.5 * (1.0 / math.pi) / 26.0
    for tau in [0.01, 0.5, 5.0]:
        g = gamma_flat(tau, j0)
        print(f"flat bath tau={tau} Gamma={g:.6f} ratio_to_Gamma0={g / gamma0:.6f}",
              flush=True)
    # 格子誤差の確認
    print(f"grid check tau=0.5 h=0.002 {gamma_tau(0.5):.8f} "
          f"h=0.001 {gamma_tau(0.5, h=0.001):.8f}", flush=True)


if __name__ == "__main__":
    main()
