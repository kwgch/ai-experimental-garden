"""exp325: HMM Viterbi vs marginal (forward-backward) decoding.

S=2, stay prob a, emission flip e. Paired comparison on identical sequences.
Alternative mechanism: most-probable path is also best per-symbol.
Robustness: sticky a=0.99, S=4. Mismatch decoder a_hat=0.5.
"""
import math, random, statistics, sys

def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))

def make(a, e, S=2):
    # transition: stay a, else uniform over others; emission: correct 1-e
    A = [[a if i == j else (1 - a) / (S - 1) for j in range(S)] for i in range(S)]
    B = [[(1 - e) if i == j else e / (S - 1) for j in range(S)] for i in range(S)]
    return A, B

def sample(rng, A, B, T):
    S = len(A)
    def draw(probs):
        u = rng.random(); c = 0.0
        for i, p in enumerate(probs):
            c += p
            if u < c:
                return i
        return S - 1
    x = [draw([1.0 / S] * S)]
    for _ in range(T - 1):
        x.append(draw(A[x[-1]]))
    y = [draw(B[s]) for s in x]
    return x, y

def marginal_decode(y, A, B):
    S, T = len(A), len(y)
    lA = [[math.log(p) for p in row] for row in A]
    lB = [[math.log(p) for p in row] for row in B]
    la = [[-math.log(S) + lB[s][y[0]] for s in range(S)]]
    for t in range(1, T):
        la.append([lB[s][y[t]] + logsumexp([la[t-1][i] + lA[i][s] for i in range(S)])
                   for s in range(S)])
    lb = [[0.0] * S for _ in range(T)]
    for t in range(T - 2, -1, -1):
        for s in range(S):
            lb[t][s] = logsumexp([lA[s][j] + lB[j][y[t+1]] + lb[t+1][j] for j in range(S)])
    post = []
    for t in range(T):
        lg = [la[t][s] + lb[t][s] for s in range(S)]
        z = logsumexp(lg)
        post.append([math.exp(v - z) for v in lg])
    dec = [max(range(S), key=lambda s: post[t][s]) for t in range(T)]
    return dec, post

def viterbi_decode(y, A, B):
    S, T = len(A), len(y)
    lA = [[math.log(p) for p in row] for row in A]
    lB = [[math.log(p) for p in row] for row in B]
    delta = [-math.log(S) + lB[s][y[0]] for s in range(S)]
    psi = []
    for t in range(1, T):
        nd, bp = [], []
        for s in range(S):
            vals = [delta[i] + lA[i][s] for i in range(S)]
            bp.append(max(range(S), key=lambda i: vals[i]))
            nd.append(max(vals) + lB[s][y[t]])
        delta, _ = nd, psi.append(bp)
    path = [max(range(S), key=lambda s: delta[s])]
    for t in range(T - 2, -1, -1):
        path.append(psi[t][path[-1]])
    return path[::-1]

def switches(seq):
    return sum(1 for i in range(1, len(seq)) if seq[i] != seq[i-1])

def run(a, e, T, reps, seed, S=2, a_hat=None, label=""):
    rng = random.Random(seed)
    A, B = make(a, e, S)
    Ad, Bd = (make(a_hat, e, S) if a_hat is not None else (A, B))
    macc, vacc, diff, disag, maxpost = [], [], [], [], []
    sw_t, sw_m, sw_v, exact_m, exact_v = [], [], [], 0, 0
    for _ in range(reps):
        x, y = sample(rng, A, B, T)
        md, post = marginal_decode(y, Ad, Bd)
        vd = viterbi_decode(y, Ad, Bd)
        ma = sum(int(md[t] == x[t]) for t in range(T)) / T
        va = sum(int(vd[t] == x[t]) for t in range(T)) / T
        macc.append(ma); vacc.append(va); diff.append(ma - va)
        disag.append(sum(int(md[t] != vd[t]) for t in range(T)) / T)
        maxpost.append(statistics.mean(max(p) for p in post))
        sw_t.append(switches(x)); sw_m.append(switches(md)); sw_v.append(switches(vd))
        exact_m += int(md == x); exact_v += int(vd == x)
    def se(v):
        return statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0
    print(f"{label} S={S} a={a} e={e} T={T} reps={reps} a_hat={a_hat}: "
          f"marg_acc={statistics.mean(macc):.5f}(med{statistics.median(macc):.4f},SE{se(macc):.5f}) "
          f"vit_acc={statistics.mean(vacc):.5f} diff={statistics.mean(diff):+.5f}(pairedSE{se(diff):.5f}) "
          f"disag={statistics.mean(disag):.5f} maxpost={statistics.mean(maxpost):.5f} "
          f"exact_m={exact_m/reps:.4f} exact_v={exact_v/reps:.4f} "
          f"switch true/m/v={statistics.mean(sw_t):.2f}/{statistics.mean(sw_m):.2f}/{statistics.mean(sw_v):.2f}")
    return statistics.mean(macc), statistics.mean(diff), statistics.mean(disag)

def main(scale=1.0):
    reps = max(20, int(400 * scale))
    print(f"scale={scale} reps={reps}")
    for e in (0.1, 0.25, 0.4):
        run(0.9, e, 200, reps, 3250 + int(e * 100), label="main")
    run(0.9, 0.25, 200, reps, 4242, label="seed2")
    run(0.5, 0.25, 200, reps, 3255, label="nomemory")
    run(0.99, 0.25, 200, reps, 3256, label="sticky")
    run(0.9, 0.25, 200, reps, 3257, a_hat=0.5, label="mismatch")
    run(0.9, 0.1, 30, max(50, int(2000 * scale)), 3258, label="exactT30")
    run(0.85, 0.4, 200, reps, 3259, S=4, label="S4")

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
