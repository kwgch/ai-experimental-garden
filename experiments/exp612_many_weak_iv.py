#!/usr/bin/env python3
"""Follow-up exp611: F sweep of median bias; many weak instruments (K=20)
push 2SLS toward OLS while LIML median stays near truth; overidentification
thins the tail.

Same model as exp611. Many-IV via orthonormalized Z (QR): signal vector m with
||m||^2 = mu2 (total concentration), A=Z'v, B=Z'u.
2SLS = ((m+A).B)/||m+A||^2. LIML needs total sums: generated from full data
in chunks with batched QR for exactness.
"""
import math
import numpy as np


def liml_from_sums(ypy, ypx, xpx, yy, yx, xx):
    """LIML beta minimizing ((y-bx)'P(y-bx))/((y-bx)'(y-bx)); scalar inputs."""
    # derivative of ratio R(b)=N(b)/D(b): solve quadratic a b^2 + bcoef b + c = 0
    # N = ypy -2b ypx + b^2 xpx ; D = yy -2b yx + b^2 xx
    # N' D - N D' = 0 -> collect powers of b
    # N' = -2ypx + 2b xpx ; D' = -2yx + 2b xx
    # Use generalized eigenvalue instead for stability:
    N = np.array([[ypy, -ypx], [-ypx, xpx]], dtype=float)
    D = np.array([[yy, -yx], [-yx, xx]], dtype=float)
    vals, vecs = np.linalg.eig(np.linalg.solve(D, N))
    v = vecs[:, int(np.argmin(vals.real))].real
    return float(v[1] / v[0])  # quadratic form vector is [1, beta]


def sim_single(n=200, pi=0.2121, rho=0.6, reps=60000, seed=621):
    rng = np.random.default_rng(seed)
    iv = np.empty(reps)
    done = 0
    while done < reps:
        m = min(2000, reps - done)
        z = rng.standard_normal((m, n)); v = rng.standard_normal((m, n)); e = rng.standard_normal((m, n))
        u = rho * v + math.sqrt(1 - rho * rho) * e
        x = pi * z + v
        iv[done:done+m] = np.einsum("ij,ij->i", z, u) / np.einsum("ij,ij->i", z, x)
        done += m
    return iv


def sim_many(n=200, K=20, mu2=9.0, rho=0.6, reps=20000, seed=622):
    """Full-data 2SLS + LIML with K instruments, total concentration mu2."""
    rng = np.random.default_rng(seed)
    pi_each = math.sqrt(mu2 / n / K)
    tsls = np.empty(reps); liml = np.empty(reps)
    done = 0
    while done < reps:
        m = min(1000, reps - done)
        Z = rng.standard_normal((m, n, K))
        v = rng.standard_normal((m, n)); e = rng.standard_normal((m, n))
        u = rho * v + math.sqrt(1 - rho * rho) * e
        x = pi_each * Z.sum(axis=2) + v
        y = u
        Q, _ = np.linalg.qr(Z)                      # (m,n,K) orthonormal
        qx = np.einsum("ijk,ij->ik", Q, x)
        qy = np.einsum("ijk,ij->ik", Q, y)
        xpx = np.einsum("ik,ik->i", qx, qx)
        ypx = np.einsum("ik,ik->i", qy, qx)
        ypy = np.einsum("ik,ik->i", qy, qy)
        xx = np.einsum("ij,ij->i", x, x); yy = np.einsum("ij,ij->i", y, y)
        yx = np.einsum("ij,ij->i", y, x)
        tsls[done:done+m] = ypx / xpx
        for i in range(m):
            liml[done+i] = liml_from_sums(ypy[i], ypx[i], xpx[i], yy[i], yx[i], xx[i])
        done += m
    return tsls, liml


def summ(name, a):
    q = np.percentile(a, [25, 50, 75])
    print(f"{name}: med={q[1]:.4f} q25={q[0]:.4f} q75={q[2]:.4f} IQR={q[2]-q[0]:.4f} "
          f"P(|.|>2)={np.mean(np.abs(a)>2):.5f} max={np.abs(a).max():.1f} mean={a.mean():.4f}")
    return q[1]


def main():
    meds = {}
    for F in (5, 10, 25):
        iv = sim_single(pi=math.sqrt((F-1)/200), seed=620+F)
        meds[F] = summ(f"single F{F}", iv)
        if F == 10:
            p_single = float(np.mean(np.abs(iv) > 2))
    print(f"median ratio F5/F25 = {meds[5]/meds[25]:.3f}")
    tsls, liml = sim_many()
    summ("K20 mu2=9 2SLS", tsls)
    summ("K20 mu2=9 LIML", liml)
    p_many = float(np.mean(np.abs(tsls) > 2))
    print(f"P(|.|>2) K20={p_many:.5f} singleF10={p_single:.5f} ratio={p_many/max(p_single,1e-9):.3f}")


if __name__ == "__main__":
    main()
