"""exp312: analytic Gaussian mechanism (Uncertainty311 follow-up).
Exact delta(sigma) for sensitivity Delta, eps; dimension geometry; zCDP composition.
Deterministic, no sampling noise."""
import math

def Phi(x):
    return 0.5*(1+math.erf(x/math.sqrt(2)))

def delta_of(sigma, eps, sens=1.0):
    a = sens/(2*sigma)
    return Phi(a - eps*sigma/sens) - math.exp(eps)*Phi(-a - eps*sigma/sens)

def sigma_min(eps, delta, sens=1.0):
    lo, hi = 1e-9, 1.0
    while delta_of(hi, eps, sens) > delta:
        hi *= 2
    for _ in range(200):
        mid = (lo+hi)/2
        if delta_of(mid, eps, sens) > delta: lo = mid
        else: hi = mid
    return (lo+hi)/2

def main():
    s = sigma_min(1.0, 1e-5)
    print(f"eps1 delta1e-5 sigma={s:.6f} check_delta={delta_of(s,1.0):.3e} "
          f"MAE={s*math.sqrt(2/math.pi):.4f} classical_sigma={math.sqrt(2*math.log(1.25e5)):.4f} laplace_MAE=1.0")
    for d in (1e-3, 1e-5, 1e-8):
        print(f"eps1 delta={d:g} sigma={sigma_min(1.0,d):.4f}")
    print(f"ratio sigma(1e-8)/sigma(1e-3)={sigma_min(1.0,1e-8)/sigma_min(1.0,1e-3):.4f}")
    for e in (0.1, 0.5, 1.0, 2.0, 4.0):
        print(f"eps={e} delta1e-5 sigma={sigma_min(e,1e-5):.4f}")
    print(f"sigma ratio eps2/eps0.5={sigma_min(2.0,1e-5)/sigma_min(0.5,1e-5):.4f}")
    print(f"sens2/sens1 ratio={sigma_min(1.0,1e-5,2.0)/s:.6f}")
    # dimension geometry, eps=1
    for d in (1, 4, 7, 10, 100, 1000):
        ratio_l2 = s*s/(2*d)      # Gauss total MSE d s^2 vs Laplace 2 d^2 (L1 sens sqrt(d))
        ratio_l1 = s*s/2          # Laplace total MSE 2d (L1 sens 1)
        print(f"d={d} MSEratio_L2sens={ratio_l2:.4f} MSEratio_L1sens={ratio_l1:.4f}")
    print(f"crossover d* L2 geometry={s*s/2:.3f}")
    # zCDP composition: total eps=1, delta=1e-5; rho solves eps=rho+2 sqrt(rho log(1/delta))
    L = math.log(1e5); b = 2*math.sqrt(L)
    sqrt_rho = (-b + math.sqrt(b*b+4))/2; rho = sqrt_rho**2
    print(f"zCDP rho_total={rho:.6f}")
    for k in (1, 5, 10, 12, 25, 100, 1000):
        sig = math.sqrt(k/(2*rho))          # per-query sigma, sens 1
        lap_scale = k/1.0                    # basic composition
        print(f"k={k} gauss_sigma={sig:.3f} gauss_MAE={sig*math.sqrt(2/math.pi):.3f} "
              f"laplace_scale={lap_scale:.1f} laplace_MAE={lap_scale:.1f} "
              f"MSEratio={sig*sig/(2*lap_scale**2):.4f}")
    print(f"MSE crossover k*={1/(4*rho):.2f} (sigma^2=k/(2rho) vs 2k^2)")

if __name__ == "__main__":
    main()
