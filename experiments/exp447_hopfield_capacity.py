"""exp447: Hopfield associative memory. Capacity cliff and its finite-size
movement, basin radius, correlated patterns collapsing to the prototype
attractor, pseudoinverse rescue, 3-mixture spurious states, synaptic
dilution robustness, synchronous-update check.
Alternative mechanism: naive independent-Gaussian crosstalk predicts
one-step m1=erf(m0/sqrt(2*alpha))=0.926 at alpha=0.2; the reaction term
should pull the final overlap below that. Overlap distributions are
bimodal near the cliff, so mean and median are both reported."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def make_patterns(N, p, rng, corr=0.0):
    proto = None
    if corr:
        proto = [rng.choice((-1, 1)) for _ in range(N)]
        q = (1.0 - math.sqrt(corr)) / 2.0  # overlap with proto = sqrt(corr)
        pat = [[proto[i] if rng.random() > q else -proto[i]
                for i in range(N)] for _ in range(p)]
    else:
        pat = [[rng.choice((-1, 1)) for _ in range(N)] for _ in range(p)]
    return pat, proto

def overlaps(pat, s):
    N = len(s)
    return [sum(pat[mu][i] * s[i] for i in range(N)) / N
            for mu in range(len(pat))]

def async_run(pat, s, rng, max_sweeps=40):
    """Hebb rule, zero diagonal, via overlap representation:
    h_i = sum_mu xi_i^mu m_mu - (p/N) s_i."""
    N, p = len(s), len(pat)
    m = overlaps(pat, s)
    diag = p / N
    for sweep in range(max_sweeps):
        changed = 0
        order = list(range(N)); rng.shuffle(order)
        for i in order:
            h = -diag * s[i]
            for mu in range(p):
                h += pat[mu][i] * m[mu]
            new = 1 if h > 0 else -1 if h < 0 else s[i]
            if new != s[i]:
                d = new - s[i]; s[i] = new; changed += 1
                step = d / N
                for mu in range(p):
                    m[mu] += pat[mu][i] * step
        if not changed:
            return m, sweep + 1, True
    return m, max_sweeps, False

def trial(N, p, flip, rng, corr=0.0, start="target"):
    pat, proto = make_patterns(N, p, rng, corr)
    if start == "mixture3":
        s = [1 if pat[0][i] + pat[1][i] + pat[2][i] > 0 else -1
             for i in range(N)]
    else:
        s = list(pat[0])
        for i in rng.sample(range(N), int(flip * N)):
            s[i] = -s[i]
    m, sweeps, fixed = async_run(pat, s, rng)
    out = dict(m0=m[0], m=m, sweeps=sweeps, fixed=fixed)
    if proto is not None:
        out["m_proto"] = sum(proto[i] * s[i] for i in range(N)) / N
    return out

def invert(A):
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)]
         for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        M[c] = [x / d for x in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [row[n:] for row in M]

def trial_pseudo(N, p, flip, rng):
    """Projection rule W = Xi (Xi^T Xi)^-1 Xi^T / N, zero diagonal removed
    approximately via W_ii subtraction; async updates with coeff=G^-1 m."""
    pat, _ = make_patterns(N, p, rng)
    G = [[sum(pat[a][i] * pat[b][i] for i in range(N)) / N
          for b in range(p)] for a in range(p)]
    Ginv = invert(G)
    s = list(pat[0])
    for i in rng.sample(range(N), int(flip * N)):
        s[i] = -s[i]
    m = overlaps(pat, s)
    coeff = [sum(Ginv[a][b] * m[b] for b in range(p)) for a in range(p)]
    # diagonal of W: (1/N) sum_ab xi_i^a Ginv_ab xi_i^b
    diag = []
    for i in range(N):
        v = [pat[a][i] for a in range(p)]
        diag.append(sum(v[a] * Ginv[a][b] * v[b]
                        for a in range(p) for b in range(p)) / N)
    for sweep in range(40):
        changed = 0
        order = list(range(N)); rng.shuffle(order)
        for i in order:
            h = sum(pat[mu][i] * coeff[mu] for mu in range(p)) - diag[i] * s[i]
            new = 1 if h > 0 else -1 if h < 0 else s[i]
            if new != s[i]:
                d = new - s[i]; s[i] = new; changed += 1
                for mu in range(p):
                    dm = pat[mu][i] * d / N
                    m[mu] += dm
                    for a in range(p):
                        coeff[a] += Ginv[a][mu] * dm
        if not changed:
            break
    return m[0]

def trial_dilute(N, p, flip, rng, keep):
    """Directed synaptic dilution via bitsets. h_i proportional to
    sum_mu xi_i^mu * (2*agree_mu_i - kept_i) over kept synapses."""
    pat, _ = make_patterns(N, p, rng)
    pat_bits = []
    for mu in range(p):
        bits = 0
        for i in range(N):
            if pat[mu][i] > 0:
                bits |= 1 << i
        pat_bits.append(bits)
    s = list(pat[0])
    for i in rng.sample(range(N), int(flip * N)):
        s[i] = -s[i]
    masks = []
    for i in range(N):
        mask = 0
        for j in range(N):
            if j != i and rng.random() < keep:
                mask |= 1 << j
        masks.append(mask)
    for sweep in range(40):
        changed = 0
        s_bits = 0
        for i in range(N):
            if s[i] > 0:
                s_bits |= 1 << i
        order = list(range(N)); rng.shuffle(order)
        for i in order:
            mask = masks[i]
            kept = mask.bit_count()
            h = 0.0
            for mu in range(p):
                agree = kept - ((pat_bits[mu] ^ s_bits) & mask).bit_count()
                h += pat[mu][i] * (2 * agree - kept)
            new = 1 if h > 0 else -1 if h < 0 else s[i]
            if new != s[i]:
                s[i] = new; changed += 1
                if new > 0:
                    s_bits |= 1 << i
                else:
                    s_bits &= ~(1 << i)
        if not changed:
            break
    return sum(pat[0][i] * s[i] for i in range(N)) / N

def trial_sync(N, p, flip, rng):
    pat, _ = make_patterns(N, p, rng)
    s = list(pat[0])
    for i in rng.sample(range(N), int(flip * N)):
        s[i] = -s[i]
    seen = {}
    for step in range(60):
        key = tuple(s)
        if key in seen:
            period = step - seen[key]
            return overlaps(pat, s)[0], period
        seen[key] = step
        m = overlaps(pat, s)
        s = [1 if sum(pat[mu][i] * m[mu] for mu in range(p)) - (p / N) * s[i] > 0
             else -1 for i in range(N)]
    return overlaps(pat, s)[0], -1

def summ(label, ms):
    succ = sum(1 for m in ms if m > 0.9) / len(ms)
    se = math.sqrt(succ * (1 - succ) / len(ms)) if 0 < succ < 1 else 0.0
    print(f"{label} n={len(ms)} mean={statistics.mean(ms):.4f} "
          f"med={statistics.median(ms):.4f} succ={succ:.4f} succ_se={se:.4f}",
          flush=True)
    return succ

def main():
    T = 36 if SCALE >= 0.5 else 8
    for alpha in [0.05, 0.08, 0.12, 0.14, 0.16, 0.20]:
        rng = random.Random(44700 + int(alpha * 1000))
        N = 384; p = int(alpha * N)
        ms = [trial(N, p, 0.1, rng)["m0"] for _ in range(T)]
        summ(f"alpha{alpha} N{N} p{p} flip0.1", ms)
    print(f"naive_m1 alpha0.20={math.erf(0.8 / math.sqrt(0.4)):.4f} "
          f"alpha0.16={math.erf(0.8 / math.sqrt(0.32)):.4f}", flush=True)
    for flip in [0.15, 0.25, 0.35, 0.45]:
        rng = random.Random(44800 + int(flip * 100))
        ms = [trial(384, 31, flip, rng)["m0"] for _ in range(T)]
        summ(f"basin alpha0.081 flip{flip}", ms)
    for N in [64, 128, 256, 512]:
        rng = random.Random(44900 + N)
        ms = [trial(N, int(0.18 * N), 0.1, rng)["m0"] for _ in range(T)]
        summ(f"finite alpha0.18 N{N}", ms)
    for corr in [0.25, 0.5]:
        rng = random.Random(45000 + int(corr * 100))
        outs = [trial(256, 20, 0.1, rng, corr=corr) for _ in range(T)]
        summ(f"corr{corr} target", [o["m0"] for o in outs])
        print(f"corr{corr} proto_mean={statistics.mean([o['m_proto'] for o in outs]):.4f} "
              f"proto_med={statistics.median([o['m_proto'] for o in outs]):.4f}",
              flush=True)
    Tp = 16 if SCALE >= 0.5 else 4
    for alpha in [0.4, 0.6]:
        rng = random.Random(45100 + int(alpha * 100))
        ms = [trial_pseudo(200, int(alpha * 200), 0.1, rng) for _ in range(Tp)]
        summ(f"pseudo alpha{alpha} N200", ms)
        rng = random.Random(45200 + int(alpha * 100))
        ms = [trial(200, int(alpha * 200), 0.1, rng)["m0"] for _ in range(Tp)]
        summ(f"hebb alpha{alpha} N200", ms)
    rng = random.Random(45300)
    outs = [trial(256, 8, 0.0, rng, start="mixture3") for _ in range(T)]
    for k in range(3):
        print(f"mixture3 m{k}_mean={statistics.mean([o['m'][k] for o in outs]):.4f} "
              f"m{k}_med={statistics.median([o['m'][k] for o in outs]):.4f}",
              flush=True)
    print(f"mixture3 other_maxabs_mean="
          f"{statistics.mean([max(abs(x) for x in o['m'][3:]) for o in outs]):.4f} "
          f"fixed_rate={sum(o['fixed'] for o in outs) / len(outs):.4f}",
          flush=True)
    for keep in [0.5, 0.1]:
        rng = random.Random(45400 + int(keep * 100))
        ms = [trial_dilute(256, 20, 0.1, rng, keep) for _ in range(T)]
        summ(f"dilute keep{keep} alpha0.078", ms)
    rng = random.Random(45500)
    res = [trial_sync(256, 20, 0.1, rng) for _ in range(T)]
    summ("sync alpha0.078", [r[0] for r in res])
    print(f"sync period_counts fixed={sum(1 for r in res if r[1] == 1)} "
          f"period2={sum(1 for r in res if r[1] == 2)} "
          f"other={sum(1 for r in res if r[1] not in (1, 2))} / {len(res)}",
          flush=True)

if __name__ == "__main__":
    main()
