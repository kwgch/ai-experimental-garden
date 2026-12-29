"""exp427: 硬いODEは陰解法なら少ないステップで済むか。

Prothero-Robinson問題 y'=λ(y-φ(t))+φ'(t), φ=cos(w t), 厳密解 y=φ。
RK4 / 後退Euler(IE) / 台形則 / SDIRK2(Alexander) / BDF2 を比較する。
代替機構: 陰解法は一律にRK4より少ないステップで済む。
頑健性: φ=cos(5t)。中心チェック: max誤差と平均誤差を分離
(BDF2のmaxは起動1歩に支配されうる)。
"""
import math
import os

SCALE = float(os.environ.get("SCALE", "1"))
T = 10.0 * SCALE if SCALE < 1 else 10.0


def run(method, lam, h, T=T, w=1.0, y0=1.0, startup="ie"):
    phi = lambda t: math.cos(w * t)
    dphi = lambda t: -w * math.sin(w * t)
    f = lambda t, y: lam * (y - phi(t)) + dphi(t)
    y, t = y0, 0.0
    n = int(round(T / h))
    errs = []
    yprev = None
    g = (2 - math.sqrt(2)) / 2

    def sdirk_step(t, y):
        Y1 = (y + h * g * (-lam * phi(t + g * h) + dphi(t + g * h))) \
            / (1 - h * g * lam)
        k1 = f(t + g * h, Y1)
        Y2 = (y + h * (1 - 2 * g) * k1
              + h * g * (-lam * phi(t + (1 - g) * h)
                         + dphi(t + (1 - g) * h))) / (1 - h * g * lam)
        k2 = f(t + (1 - g) * h, Y2)
        return y + h * 0.5 * (k1 + k2)

    for i in range(n):
        if method == "rk4":
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h * k1 / 2)
            k3 = f(t + h / 2, y + h * k2 / 2)
            k4 = f(t + h, y + h * k3)
            y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        elif method == "ie":
            y = (y + h * (-lam * phi(t + h) + dphi(t + h))) / (1 - h * lam)
        elif method == "trap":
            y = (y + h / 2 * f(t, y)
                 + h / 2 * (-lam * phi(t + h) + dphi(t + h))) \
                / (1 - h * lam / 2)
        elif method == "sdirk2":
            y = sdirk_step(t, y)
        elif method == "bdf2":
            if i == 0:
                if startup == "exact":
                    ynew = phi(h)
                elif startup == "sdirk2":
                    ynew = sdirk_step(t, y)
                else:
                    ynew = (y + h * (-lam * phi(t + h) + dphi(t + h))) \
                        / (1 - h * lam)
            else:
                ynew = ((4 * y - yprev) / 3
                        + (2 * h / 3) * (-lam * phi(t + h) + dphi(t + h))) \
                    / (1 - 2 * h * lam / 3)
            yprev, y = y, ynew
        else:
            raise ValueError(method)
        t += h
        errs.append(abs(y - phi(t)))
        if not math.isfinite(y) or abs(y) > 1e12:
            break
    return dict(n=n, max=max(errs), mean=sum(errs) / len(errs),
                last=errs[-1])


def steps_to_tol(method, lam, tol):
    h = 0.4
    while h > 1e-6:
        r = run(method, lam, h, T=10.0)
        if r["max"] <= tol:
            return round(10.0 / h), h, r["max"]
        h /= 1.5
    return None


def main():
    print("Q1 rk4 cliff lam=-1000")
    for h in (0.0025, 0.0027, 0.00278, 0.0028, 0.003):
        r = run("rk4", -1000, h)
        print(f"  h={h} max={r['max']:.3e} mean={r['mean']:.3e}")
    print("Q2 on-manifold h=0.1 lam=-1000")
    for m in ("trap", "ie", "sdirk2", "bdf2"):
        r = run(m, -1000, 0.1)
        print(f"  {m} max={r['max']:.3e} mean={r['mean']:.3e}")
    print("Q3 lambda scaling h=0.1 max")
    for m in ("ie", "trap", "sdirk2", "bdf2"):
        vals = [run(m, lam, 0.1)["max"] for lam in (-10, -100, -1000, -10000)]
        print(f"  {m} " + " ".join(f"{v:.3e}" for v in vals)
              + f" ratio100/10000={vals[1] / vals[3]:.1f}")
    print("Q4 h order mean lam=-1000")
    for m in ("ie", "trap", "sdirk2", "bdf2"):
        vals = [run(m, -1000, h)["mean"] for h in (0.2, 0.1, 0.05, 0.025)]
        print(f"  {m} " + " ".join(f"{v:.3e}" for v in vals)
              + f" ratio.1/.05={vals[1] / vals[2]:.2f}")
    print("Q5 off-manifold y0=2 h=0.1 lam=-1000")
    for m, h in (("trap", 0.1), ("trap", 0.01), ("ie", 0.1),
                 ("sdirk2", 0.1), ("bdf2", 0.1)):
        r = run(m, -1000, h, y0=2.0)
        print(f"  {m} h={h} max={r['max']:.3e} mean={r['mean']:.3e} "
              f"last={r['last']:.3e}")
    print("Q6 steps to tol lam=-1000 T=10")
    for tol in (1e-4, 1e-6, 1e-8):
        for m in ("rk4", "ie", "trap", "sdirk2", "bdf2"):
            print(f"  tol={tol:g} {m} {steps_to_tol(m, -1000, tol)}")
    print("Q7 robustness w=5 h=0.05 lam=-1000")
    for m in ("trap", "ie", "sdirk2", "bdf2"):
        r = run(m, -1000, 0.05, w=5.0)
        print(f"  {m} max={r['max']:.3e} mean={r['mean']:.3e}")
    print("Q8 bdf2 startup h=0.1 lam=-1000")
    for s in ("ie", "sdirk2", "exact"):
        r = run("bdf2", -1000, 0.1, startup=s)
        print(f"  {s} max={r['max']:.3e} mean={r['mean']:.3e} "
              f"max/mean={r['max'] / r['mean']:.1f}")
    print("extra nonstiff lam=-1 h=0.1")
    for m in ("rk4", "ie", "trap", "sdirk2", "bdf2"):
        r = run(m, -1, 0.1)
        print(f"  {m} max={r['max']:.3e} mean={r['mean']:.3e}")


if __name__ == "__main__":
    main()
