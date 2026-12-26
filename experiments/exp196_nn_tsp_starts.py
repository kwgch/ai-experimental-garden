"""exp196: NN-TSP macroscopic jump vs start position / closing edge.

Same point sets (n=800 unit square), NN tours from random / centroid-nearest /
corner-nearest starts, open path (no closing edge), best of 12 random starts.
"""
import sys
import numpy as np


def nn_tour(pts, start):
    n = len(pts)
    visited = np.zeros(n, bool)
    order = [start]
    visited[start] = True
    cur = start
    edges = []
    for _ in range(n - 1):
        d = np.hypot(pts[:, 0] - pts[cur, 0], pts[:, 1] - pts[cur, 1])
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        edges.append(float(d[nxt]))
        visited[nxt] = True
        order.append(nxt)
        cur = nxt
    closing = float(np.hypot(pts[order[0], 0] - pts[cur, 0],
                             pts[order[0], 1] - pts[cur, 1]))
    return order, np.array(edges), closing


def stats(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                sd=float(x.std(ddof=1)), se=float(x.std(ddof=1) / np.sqrt(len(x))))


def main():
    smoke = "--smoke" in sys.argv
    n = 200 if smoke else 800
    trials = 4 if smoke else 60
    rng = np.random.default_rng(196001)
    rec = {k: [] for k in ["c_rand", "c_cent", "c_corner", "c_open", "c_best",
                           "max_open", "max_closed", "closing",
                           "closing_is_max", "max_pos_frac"]}
    for _ in range(trials):
        pts = rng.random((n, 2))
        starts_rand = rng.choice(n, size=12, replace=False)
        tours = {}
        for name, s in [("rand", int(starts_rand[0])),
                        ("cent", int(np.argmin(np.sum((pts - pts.mean(0)) ** 2, 1)))),
                        ("corner", int(np.argmin(np.sum(pts ** 2, 1))))]:
            tours[name] = nn_tour(pts, s)
        best = min((nn_tour(pts, int(s)) for s in starts_rand),
                   key=lambda t: t[1].sum() + t[2])
        sq = np.sqrt(n)
        for name, key in [("rand", "c_rand"), ("cent", "c_cent"), ("corner", "c_corner")]:
            _, e, cl = tours[name]
            rec[key].append((e.sum() + cl) / sq)
        _, e, cl = tours["rand"]
        rec["c_open"].append(e.sum() / sq)
        rec["c_best"].append((best[1].sum() + best[2]) / sq)
        rec["max_open"].append(e.max())
        rec["max_closed"].append(max(e.max(), cl))
        rec["closing"].append(cl)
        rec["closing_is_max"].append(1.0 if cl >= e.max() else 0.0)
        all_e = np.append(e, cl)
        rec["max_pos_frac"].append((int(np.argmax(all_e)) + 1) / n)
    print(f"n={n} trials={trials}")
    for k, v in rec.items():
        print(k, stats(v))
    print("c_cent-c_rand", stats(np.array(rec["c_cent"]) - np.array(rec["c_rand"])))
    print("c_corner-c_rand", stats(np.array(rec["c_corner"]) - np.array(rec["c_rand"])))
    print("c_best-c_rand", stats(np.array(rec["c_best"]) - np.array(rec["c_rand"])))


if __name__ == "__main__":
    main()
