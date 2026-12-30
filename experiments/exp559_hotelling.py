"""exp559: Hotelling 2 vs 3 candidates, exact grid enumeration + dynamics.

Voters on [0,1] vote for nearest candidate (ties at same position split the
region equally). Positions on a 0.01 grid. Optional alienation radius r:
voters farther than r from every candidate abstain (used by exp560).
"""
import math

GRID = [i / 100 for i in range(101)]
TOL = 1e-12


def cdf_uniform(x):
    return min(1.0, max(0.0, x))


def cdf_beta_half(x):
    x = min(1.0, max(0.0, x))
    return 2.0 / math.pi * math.asin(math.sqrt(x))


def cdf_beta_2(x):
    x = min(1.0, max(0.0, x))
    return 3.0 * x * x - 2.0 * x * x * x


def mover_share(x, opponents, cdf=cdf_uniform, r=None):
    """Share of a candidate at x facing opponents (list, any order)."""
    opp = sorted(opponents)
    if not opp:
        lo, hi, split = 0.0, 1.0, 1
    elif len(opp) == 1:
        a = opp[0]
        if x < a:
            lo, hi, split = 0.0, (x + a) / 2, 1
        elif x > a:
            lo, hi, split = (a + x) / 2, 1.0, 1
        else:
            lo, hi, split = 0.0, 1.0, 2
    else:
        a, b = opp[0], opp[-1]
        if x < a:
            lo, hi, split = 0.0, (x + a) / 2, 1
        elif x > b:
            lo, hi, split = (b + x) / 2, 1.0, 1
        elif x == a == b:
            lo, hi, split = 0.0, 1.0, 1 + len(opp)
        elif x == a:
            lo, hi, split = 0.0, (a + b) / 2, 1 + opp.count(a)
        elif x == b:
            lo, hi, split = (a + b) / 2, 1.0, 1 + opp.count(b)
        else:  # a < x < b, no opponent strictly between matters for 2 opp
            lo, hi, split = (a + x) / 2, (x + b) / 2, 1
    if r is not None:
        lo = max(lo, x - r)
        hi = min(hi, x + r)
    if hi <= lo:
        return 0.0
    return (cdf(hi) - cdf(lo)) / split


def shares(positions, cdf=cdf_uniform, r=None):
    return [mover_share(p, positions[:i] + positions[i + 1:], cdf, r)
            for i, p in enumerate(positions)]


def best_response(opponents, cdf=cdf_uniform, r=None):
    vals = [(mover_share(x, opponents, cdf, r), x) for x in GRID]
    best = max(v for v, _ in vals)
    return best, [x for v, x in vals if v >= best - TOL]


def nash_count(ncand, cdf=cdf_uniform, r=None, examples=0):
    """Ordered Nash count via unordered enumeration with multiplicity."""
    # best response value for every opponent multiset of size ncand-1
    from itertools import combinations_with_replacement
    best = {}
    for opp in combinations_with_replacement(GRID, ncand - 1):
        best[opp] = best_response(list(opp), cdf, r)[0]
    total = 0
    found = []
    for cfg in combinations_with_replacement(GRID, ncand):
        ok = True
        for i in range(ncand):
            opp = tuple(sorted(cfg[:i] + cfg[i + 1:]))
            cur = mover_share(cfg[i], list(opp), cdf, r)
            if cur < best[opp] - 1e-9:
                ok = False
                break
        if ok:
            distinct = len(set(cfg))
            mult = 1 if distinct == 1 else (3 if distinct == 2 else 6)
            if ncand == 2:
                mult = 1 if distinct == 1 else 2
            total += mult
            if len(found) < examples:
                found.append(cfg)
    return total, found


def dynamics(start, steps, cdf=cdf_uniform, r=None):
    pos = list(start)
    moves = 0
    max_share = max(shares(pos, cdf, r))
    seen = {}
    cycle = None
    for step in range(steps):
        i = step % len(pos)
        opp = pos[:i] + pos[i + 1:]
        best, argmax = best_response(opp, cdf, r)
        cur = mover_share(pos[i], opp, cdf, r)
        if cur < best - 1e-9:
            target = min(argmax, key=lambda x: (abs(x - pos[i]), x))
            pos[i] = target
            moves += 1
        max_share = max(max_share, max(shares(pos, cdf, r)))
        key = (tuple(pos), (step + 1) % len(pos))
        if key in seen and cycle is None:
            cycle = (seen[key], step + 1, step + 1 - seen[key])
        seen.setdefault(key, step + 1)
    return pos, moves, max_share, cycle


def main():
    for name, cdf in [("uniform", cdf_uniform)]:
        n2, ex2 = nash_count(2, cdf, examples=5)
        print(f"{name} 2cand nash_ordered={n2} examples={ex2}", flush=True)
        n3, ex3 = nash_count(3, cdf, examples=5)
        print(f"{name} 3cand nash_ordered={n3} examples={ex3}", flush=True)
    q = [0.25, 0.5, 0.75]
    qs = shares(q)
    gains = []
    for i in range(3):
        opp = q[:i] + q[i + 1:]
        best, argmax = best_response(opp)
        gains.append(best - qs[i])
        print(f"quartile cand{i} share={qs[i]:.4f} best={best:.4f} "
              f"argmax={argmax[:3]} gain={best - qs[i]:.4f}", flush=True)
    print(f"quartile max_gain={max(gains):.4f}", flush=True)
    pos, moves, ms, cyc = dynamics([0.2, 0.8], 200)
    print(f"dyn2 final={pos} moves={moves} max_share={ms:.4f} cycle={cyc}",
          flush=True)
    # moves-to-converge: first step after which no move in next 10 steps
    pos, moves, ms, cyc = dynamics(q, 1000)
    print(f"dyn3 final={pos} moves={moves}/1000 max_share={ms:.4f} "
          f"cycle(first_repeat_from,to,period)={cyc}", flush=True)
    for name, cdf in [("beta0.5", cdf_beta_half), ("beta2", cdf_beta_2)]:
        n3, ex3 = nash_count(3, cdf, examples=5)
        print(f"{name} 3cand nash_ordered={n3} examples={ex3}", flush=True)
        print(f"{name} quartile shares={[round(s,4) for s in shares(q, cdf)]}",
              flush=True)


if __name__ == "__main__":
    main()
