#!/usr/bin/env python3
"""exp413: Aho-Corasick failure-following vs completed goto table --
steps/char is amortized ~<=2, but cache misses separate by table
size and access spread.

Three implementations on identical pattern sets / texts:
  sparse : CSR edges (8B/edge) binary-searched + failure array (4B)
  goto   : completed transition table states x sigma int32
  hybrid : root transitions dense (sigma int32), rest sparse
Metrics per char: failure-following steps (state visits), line
touches (64B lines), LRU misses with 1024-line (64KB) cache.
Pilot (P2000 len8, text100k): sigma4 random steps1.860 sparse
miss0.347 goto0.230; sigma26 random steps1.990 touches6.589 goto
miss0.442; sigma26 fragment goto miss0.826 > sparse0.642;
sigma256 random sparse miss0.049 << goto0.766 (table 14.2MB vs
167KB), touches10.916; sigma256 fragment goto0.934 sparse0.438;
repetitive a^k b maxfail50 yet steps1.999.
Alternative mechanism: completed goto (1 touch/char) always wins
cache misses too.  Centre check: P, pattern length, text length,
reps explicit; means with rep_sd; match counts must agree across
implementations (asserted).
"""
import os
import random
from collections import OrderedDict, deque
from statistics import mean, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def build(patterns):
    nxt = [{}]
    fail = [0]
    out = [0]
    for p in patterns:
        s = 0
        for ch in p:
            if ch not in nxt[s]:
                nxt[s][ch] = len(nxt)
                nxt.append({})
                fail.append(0)
                out.append(0)
            s = nxt[s][ch]
        out[s] += 1
    q = deque(nxt[0].values())
    while q:
        r = q.popleft()
        for ch, s in nxt[r].items():
            f = fail[r]
            while f and ch not in nxt[f]:
                f = fail[f]
            fail[s] = nxt[f].get(ch, 0)
            out[s] += out[fail[s]]
            q.append(s)
    return nxt, fail, out


def build_goto(nxt, fail, sigma):
    S = len(nxt)
    goto = [[0] * sigma for _ in range(S)]
    q = deque()
    for ch in range(sigma):
        s2 = nxt[0].get(ch, 0)
        goto[0][ch] = s2
        if s2:
            q.append(s2)
    seen = set(q)
    while q:
        r = q.popleft()
        gr, gf = goto[r], goto[fail[r]]
        for ch in range(sigma):
            if ch in nxt[r]:
                gr[ch] = nxt[r][ch]
                if nxt[r][ch] not in seen:
                    seen.add(nxt[r][ch])
                    q.append(nxt[r][ch])
            else:
                gr[ch] = gf[ch]
    return goto


def lru_misses(seq, cap=1024):
    c = OrderedDict()
    miss = 0
    for x in seq:
        if x in c:
            c.move_to_end(x)
        else:
            miss += 1
            c[x] = 1
            if len(c) > cap:
                c.popitem(last=False)
    return miss


def scan(nxt, fail, out, sigma, text):
    """Return dict of per-char metrics for sparse/goto/hybrid."""
    S = len(nxt)
    eoff, edges = [], []
    for s in range(S):
        eoff.append(len(edges))
        for ch in sorted(nxt[s]):
            edges.append((ch, nxt[s][ch]))
    eoff.append(len(edges))
    goto = build_goto(nxt, fail, sigma)
    root = goto[0]

    def sparse_scan(hybrid):
        s = steps = matches = maxfail = 0
        seq = []
        for ch in text:
            f = 0
            while True:
                steps += 1
                if hybrid and s == 0:
                    seq.append(("r", (ch * 4) // 64))
                    s = root[ch]
                    break
                lo, hi = eoff[s], eoff[s + 1]
                a, b, found = lo, hi, None
                while a < b:
                    i = (a + b) // 2
                    seq.append(("e", (i * 8) // 64))
                    if edges[i][0] == ch:
                        found = edges[i][1]
                        break
                    if edges[i][0] < ch:
                        a = i + 1
                    else:
                        b = i
                if found is not None:
                    s = found
                    break
                if s == 0:
                    break
                seq.append(("f", (s * 4) // 64))
                s = fail[s]
                f += 1
            maxfail = max(maxfail, f)
            matches += out[s]
        return steps, matches, maxfail, seq

    steps, m1, maxfail, seq = sparse_scan(False)
    _, m2, _, hseq = sparse_scan(True)
    s = m3 = 0
    gseq = []
    for ch in text:
        gseq.append(("g", ((s * sigma + ch) * 4) // 64))
        s = goto[s][ch]
        m3 += out[s]
    assert m1 == m2 == m3, (m1, m2, m3)
    n = len(text)
    return {
        "states": S, "matches": m1, "maxfail": maxfail,
        "steps": steps / n,
        "sparse_touches": len(seq) / n,
        "sparse_miss": lru_misses(seq) / n,
        "hybrid_touches": len(hseq) / n,
        "hybrid_miss": lru_misses(hseq) / n,
        "goto_miss": lru_misses(gseq) / n,
        "goto_kb": S * sigma * 4 / 1024,
        "sparse_kb": (len(edges) * 8 + S * 4) / 1024,
    }


def condition(sigma, plen, kind, reps, seed0):
    rows = []
    npat = max(50, int(2000 * SCALE))
    tlen = max(5000, int(200000 * SCALE))
    for r in range(reps):
        rng = random.Random(seed0 + r)
        pats = [[rng.randrange(sigma) for _ in range(plen)]
                for _ in range(npat)]
        if kind == "random":
            text = [rng.randrange(sigma) for _ in range(tlen)]
        else:  # fragment: pattern prefixes concatenated
            text = []
            while len(text) < tlen:
                p = rng.choice(pats)
                text += p[:rng.randrange(1, plen + 1)]
            text = text[:tlen]
        nxt, fail, out = build(pats)
        rows.append(scan(nxt, fail, out, sigma, text))
    return rows


def report(name, rows):
    def ms(k):
        v = [r[k] for r in rows]
        return f"{mean(v):.3f}(sd{pstdev(v):.3f})"
    print(f"{name}: states={rows[0]['states']} matches={rows[0]['matches']} "
          f"maxfail={max(r['maxfail'] for r in rows)} steps={ms('steps')} "
          f"sparse_touches={ms('sparse_touches')} sparse_miss={ms('sparse_miss')} "
          f"hybrid_touches={ms('hybrid_touches')} hybrid_miss={ms('hybrid_miss')} "
          f"goto_miss={ms('goto_miss')} goto_kb={rows[0]['goto_kb']:.0f} "
          f"sparse_kb={rows[0]['sparse_kb']:.0f}", flush=True)


def main():
    reps = max(1, int(4 * SCALE)) if SCALE < 1 else 4
    for sigma in (4, 26, 256):
        for kind in ("random", "frag"):
            report(f"sigma{sigma} len8 {kind}",
                   condition(sigma, 8, kind, reps, 41300 + sigma))
    report("sigma26 len16 frag", condition(26, 16, "frag", reps, 41400))
    # repetitive adversarial: patterns a^k b, text (a^5000 b)*
    pats = [[0] * k + [1] for k in range(1, 51)]
    text = ([0] * 5000 + [1]) * max(2, int(40 * SCALE))
    nxt, fail, out = build(pats)
    report("repetitive a^k b", [scan(nxt, fail, out, 2, text)])


if __name__ == "__main__":
    main()
