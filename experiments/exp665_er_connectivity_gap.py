"""ER random graph process: does connectivity arrive with the last isolated
vertex, and how do mean/median of the gap separate?

Edges are added in uniform random order (sampled without replacement by
rejection; duplicates are rare at the sparse threshold).  Record
m_iso  = first m with minimum degree >= 1
m_conn = first m with the graph connected
gap    = m_conn - m_iso >= 0
Theory: P(gap=0) -> 1 (small components of size >=2 are rare at
p ~ log n / n), but conditional on a size-2 component surviving, the wait
to hit its cut is ~ n/4 edges, so E[gap] ~ (log n)/4 grows while the
median gap is 0.  X = 2*m_conn/n - log n should be Gumbel
(mean gamma, median -log log 2, sd pi/sqrt(6)).
Alternative mechanism: if minimum degree >= 2 determined connectivity,
X would centre near log log n + gamma instead of gamma.
"""
import math
import random
import statistics
import sys


def run_edges(n, edges, want_min2=False):
    """Deterministic edge order -> (m_iso, m_conn, smallest_comp_at_iso, m_min2)."""
    parent = list(range(n))
    size = [1] * n
    degree = [0] * n
    components = n
    isolated = n
    deg_le1 = n
    m_iso = m_conn = m_min2 = None
    smallest_at_iso = None

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for m, (u, v) in enumerate(edges, start=1):
        for w in (u, v):
            if degree[w] == 0:
                isolated -= 1
            if degree[w] == 1:
                deg_le1 -= 1
            degree[w] += 1
        ru, rv = find(u), find(v)
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            components -= 1
        if m_iso is None and isolated == 0:
            m_iso = m
            if components > 1:
                roots = {}
                for w in range(n):
                    r = find(w)
                    roots[r] = roots.get(r, 0) + 1
                smallest_at_iso = min(roots.values())
        if m_conn is None and components == 1:
            m_conn = m
        if m_min2 is None and deg_le1 == 0:
            m_min2 = m
        if m_conn is not None and (not want_min2 or m_min2 is not None):
            break
    return m_iso, m_conn, smallest_at_iso, m_min2


def simulate(n, reps, seed, want_min2=False):
    rng = random.Random(seed)
    gaps, xs, causes, extra_min2 = [], [], [], []
    total_pairs = n * (n - 1) // 2
    for _ in range(reps):
        seen = set()
        edges = []

        def edge_stream():
            while True:
                code = rng.randrange(total_pairs)
                if code in seen:
                    continue
                seen.add(code)
                # decode triangular code -> (u, v), u < v
                u = int((2 * n - 1 - math.isqrt((2 * n - 1) ** 2 - 8 * code)) // 2)
                while u * (2 * n - u - 1) // 2 > code:
                    u -= 1
                while (u + 1) * (2 * n - u - 2) // 2 <= code:
                    u += 1
                v = u + 1 + (code - u * (2 * n - u - 1) // 2)
                edges.append((u, v))
                yield (u, v)

        m_iso, m_conn, smallest, m_min2 = run_edges(n, edge_stream(), want_min2)
        assert m_iso is not None and m_conn is not None and m_conn >= m_iso
        gaps.append(m_conn - m_iso)
        xs.append(2 * m_conn / n - math.log(n))
        if m_conn > m_iso:
            causes.append(smallest)
        if want_min2:
            extra_min2.append(m_min2 - m_conn)
    return {"n": n, "reps": reps, "gaps": gaps, "xs": xs,
            "causes": causes, "extra_min2": extra_min2}


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def summarise(res):
    gaps = sorted(res["gaps"])
    xs = res["xs"]
    reps = res["reps"]
    p0 = sum(1 for g in gaps if g == 0) / reps
    out = {
        "n": res["n"], "reps": reps, "p_gap0": p0,
        "p_gap0_se": math.sqrt(p0 * (1 - p0) / reps),
        "gap_mean": statistics.fmean(gaps),
        "gap_mean_se": statistics.pstdev(gaps) / math.sqrt(reps),
        "gap_median": statistics.median(gaps),
        "gap_p95": quantile(gaps, 0.95), "gap_p99": quantile(gaps, 0.99),
        "gap_max": gaps[-1],
        "x_mean": statistics.fmean(xs), "x_median": statistics.median(xs),
        "x_sd": statistics.pstdev(xs),
        "cause_k2_share": (sum(1 for c in res["causes"] if c == 2)
                           / len(res["causes"])) if res["causes"] else float("nan"),
        "n_gap_pos": len(res["causes"]),
    }
    if res["extra_min2"]:
        out["extra_min2_mean"] = statistics.fmean(res["extra_min2"])
        out["extra_min2_median"] = statistics.median(res["extra_min2"])
    return out


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    for n, reps, seed in [(200, 20000 // scale, 665), (100, 20000 // scale, 1665)]:
        s = summarise(simulate(n, reps, seed))
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                       for k, v in s.items()), flush=True)


if __name__ == "__main__":
    main()
