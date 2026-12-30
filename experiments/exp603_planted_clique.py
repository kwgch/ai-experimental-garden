"""exp603: planted clique spectral threshold (BBP) vs information threshold.

n=1600, G(n,p) + planted clique/dense subgraph. Centered adjacency leading
eigenpair via eigsh; spectral top-k recall vs degree top-k recall.
Theory: theta = k*(p_in-p), sigma^2 = p(1-p); spike iff theta > sigma*sqrt(n),
lambda = theta + sigma^2 n/theta, overlap^2 = 1 - sigma^2 n/theta^2.
"""
import numpy as np
from scipy.sparse.linalg import eigsh


def gen(n, k, p=0.5, p_in=1.0, rng=None):
    """Return (centered adjacency float32, planted mask). Planted set = first k."""
    rng = rng or np.random.default_rng(0)
    u = rng.random((n, n), dtype=np.float32)
    A = (u < p).astype(np.float32)
    A = np.triu(A, 1)
    A = A + A.T
    if k > 0:
        if p_in >= 1.0:
            A[:k, :k] = 1.0
        else:
            u2 = rng.random((k, k), dtype=np.float32)
            B = (u2 < p_in).astype(np.float32)
            B = np.triu(B, 1)
            A[:k, :k] = B + B.T
        np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    C = A - np.float32(p)
    np.fill_diagonal(C, 0.0)
    mask = np.zeros(n, dtype=bool)
    mask[:k] = True
    return C, deg, mask


def leading(C, rng):
    n = C.shape[0]
    v0 = rng.standard_normal(n)
    vals, vecs = eigsh(C, k=1, which="LA", v0=v0, tol=1e-6, maxiter=5000)
    v = vecs[:, 0]
    if v.sum() < 0:
        v = -v
    return float(vals[0]), v


def trial(n, k, p=0.5, p_in=1.0, rng=None, fixed_k=None):
    rng = rng or np.random.default_rng(0)
    C, deg, mask = gen(n, k, p, p_in, rng)
    lam, v = leading(C, rng)
    kk = fixed_k if fixed_k is not None else k
    top_spec = np.argsort(-v)[:kk]
    top_deg = np.argsort(-deg)[:kk]
    if k > 0:
        u = mask / np.sqrt(k)
        ov2 = float((v @ u) ** 2)
        rec_spec = float(mask[top_spec].mean())
        rec_deg = float(mask[top_deg].mean())
    else:
        ov2 = float((v[:kk].sum() / np.sqrt(kk)) ** 2)
        rec_spec = float((top_spec < kk).mean())
        rec_deg = float((top_deg < kk).mean())
    return dict(lam=lam, ov2=ov2, rec_spec=rec_spec, rec_deg=rec_deg)


def summ(rows, key):
    x = np.array([r[key] for r in rows])
    return x.mean(), np.median(x), x.std(ddof=1) / np.sqrt(len(x))


def run_condition(label, reps, seed, **kw):
    rng = np.random.default_rng(seed)
    rows = [trial(rng=rng, **kw) for _ in range(reps)]
    out = {}
    parts = []
    for key in ("lam", "ov2", "rec_spec", "rec_deg"):
        m, med, se = summ(rows, key)
        out[key] = (m, med, se)
        parts.append(f"{key} mean={m:.4f} med={med:.4f} se={se:.4f}")
    print(label, "reps", reps, " | ".join(parts), flush=True)
    return out


def main():
    n = 1600
    for i, k in enumerate([16, 32, 48, 64, 96]):
        run_condition(f"clique k={k}", 40, 60300 + i, n=n, k=k)
    run_condition("null fixed64", 40, 60310, n=n, k=0, fixed_k=64)
    run_condition("dense p_in=0.75 k=96", 40, 60311, n=n, k=96, p_in=0.75)
    run_condition("p_bg=0.25 clique k=32", 40, 60312, n=n, k=32, p=0.25)


if __name__ == "__main__":
    main()
