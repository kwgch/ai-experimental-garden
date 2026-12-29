"""exp450 (follow-up, Uncertainty449): Hopfield prototype collapse.
Centering (subtracting b*prototype) removes the common component but weakens
majority-bit signal, so the optimal b is below sqrt(corr); pseudoinverse
whitening recovers the individual subspace even at strong correlation.
Also alpha_c(N) extrapolation to N=2048. Alternative mechanisms: centering
suffices / centering recovers at larger N (finite-N noise).
Overlap summaries separate mean/median/success (bimodal near cliffs)."""
import math, os, statistics
import numpy as np

SCALE = float(os.environ.get("SCALE", "1"))

def make_patterns(N, p, rng, corr=0.0):
    if corr:
        proto = rng.choice([-1.0, 1.0], size=N)
        q = (1.0 - math.sqrt(corr)) / 2.0
        flip = rng.random((p, N)) < q
        pat = np.where(flip, -proto, proto)
        return pat, proto
    return rng.choice([-1.0, 1.0], size=(p, N)), None

def async_run(W, s, rng, max_sweeps=40):
    """Asynchronous sign updates with field h = W s maintained incrementally."""
    s = s.copy()
    h = W @ s
    N = len(s)
    for _ in range(max_sweeps):
        changed = 0
        for i in rng.permutation(N):
            new = 1.0 if h[i] > 0 else -1.0 if h[i] < 0 else s[i]
            if new != s[i]:
                d = new - s[i]
                s[i] = new
                h = h + W[:, i] * d
                changed += 1
        if not changed:
            break
    return s

def hebb_W(pat):
    N = pat.shape[1]
    W = pat.T @ pat / N
    np.fill_diagonal(W, 0.0)
    return W

def eta_W(eta):
    N = eta.shape[1]
    W = eta.T @ eta / N
    np.fill_diagonal(W, 0.0)
    return W

def pseudo_W(pat):
    N = pat.shape[1]
    G = pat @ pat.T / N
    W = pat.T @ np.linalg.inv(G) @ pat / N
    np.fill_diagonal(W, 0.0)
    return W

def trial(N, p, flip, rng, corr=0.0, mode="hebb"):
    pat, proto = make_patterns(N, p, rng, corr)
    s = pat[0].copy()
    idx = rng.choice(N, size=int(flip * N), replace=False)
    s[idx] = -s[idx]
    if mode == "hebb":
        W = hebb_W(pat)
    elif mode == "pseudo":
        W = pseudo_W(pat)
    elif mode.startswith("b"):
        frac = float(mode[1:])
        eta = pat - frac * math.sqrt(corr) * proto
        W = eta_W(eta)
    elif mode == "mean_sub":
        eta = pat - pat.mean(axis=0, keepdims=True)
        W = eta_W(eta)
    else:
        raise ValueError(mode)
    s = async_run(W, s, rng)
    out = {"m0": float(pat[0] @ s / N)}
    if proto is not None:
        out["m_proto"] = float(proto @ s / N)
    return out

def summ(label, ms):
    succ = sum(1 for m in ms if m > 0.9) / len(ms)
    se = math.sqrt(succ * (1 - succ) / len(ms)) if 0 < succ < 1 else 0.0
    print(f"{label} n={len(ms)} mean={statistics.mean(ms):.4f} "
          f"med={statistics.median(ms):.4f} succ={succ:.4f} succ_se={se:.4f}",
          flush=True)
    return succ

def run(label, N, p, flip, T, seed, corr=0.0, mode="hebb"):
    rng = np.random.default_rng(seed)
    outs = [trial(N, p, flip, rng, corr=corr, mode=mode) for _ in range(T)]
    summ(label, [o["m0"] for o in outs])
    if corr:
        ps = [o["m_proto"] for o in outs]
        print(f"{label} proto mean={statistics.mean(ps):.4f} "
              f"med={statistics.median(ps):.4f}", flush=True)

def main():
    T = 32 if SCALE >= 0.5 else 6
    # alpha cliff extrapolation
    for alpha in [0.12, 0.14, 0.16]:
        run(f"alpha{alpha} N2048 flip0.1", 2048, int(alpha * 2048), 0.1,
            T, 45000 + int(alpha * 1000))
    # correlation: hebb vs centering vs whitening at unmeasured corr
    for corr in [0.36, 0.64]:
        for mode in ["hebb", "b0.75", "b1.0", "pseudo"]:
            run(f"corr{corr} {mode} N256 p20", 256, 20, 0.1, T,
                45100 + int(corr * 100), corr=corr, mode=mode)
    # centering scale invariance at corr0.25, larger N
    for mode in ["b0.75", "b1.0", "mean_sub"]:
        run(f"corr0.25 {mode} N1024 p80", 1024, 80, 0.1, T // 2,
            45200, corr=0.25, mode=mode)
    # b optimum at N512
    for mode in ["b0.5", "b0.65", "b0.75", "b0.85", "b1.0"]:
        run(f"corr0.25 {mode} N512 p40", 512, 40, 0.1, T,
            45300, corr=0.25, mode=mode)
    # pseudoinverse capacity under correlation
    for corr, alpha in [(0.25, 0.5), (0.25, 0.65), (0.5, 0.5)]:
        run(f"pseudo corr{corr} alpha{alpha} N256", 256,
            int(alpha * 256), 0.1, T // 2, 45400 + int(alpha * 100),
            corr=corr, mode="pseudo")
    # robustness: larger flip under whitening
    run("pseudo corr0.36 flip0.3 N256 p20", 256, 20, 0.3, T,
        45500, corr=0.36, mode="pseudo")
    run("hebb corr0.36 flip0.3 N256 p20", 256, 20, 0.3, T,
        45501, corr=0.36, mode="hebb")

if __name__ == "__main__":
    main()
