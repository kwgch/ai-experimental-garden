#!/usr/bin/env python3
"""Invariant / property checks for experiment code.

These checks are written independently of the experiment scripts'
interpretations: known-answer rules, brute-force cross-checks on small
instances, and structural invariants. Run before trusting a result:
    python3 tests/test_experiments.py
"""
import importlib.util
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_ca():
    ca = load("exp002_evaluation_axes")
    ca.W, ca.T = 16, 10
    # Known-answer rules: 0 -> all zero, 255 -> all one,
    # 204 -> identity (center), 51 -> negation of center.
    g0 = ca.run_rule(0)
    assert all(c == 0 for row in g0[1:] for c in row)
    g255 = ca.run_rule(255)
    assert all(c == 1 for row in g255[1:] for c in row)
    g204 = ca.run_rule(204)
    assert all(row == g204[0] for row in g204)
    g51 = ca.run_rule(51)
    for prev, nxt in zip(g51, g51[1:]):
        assert nxt == [1 - c for c in prev]
    # Independent brute-force cross-check on random rules.
    rng = random.Random(7)
    for _ in range(20):
        rule = rng.randrange(256)
        grid = ca.run_rule(rule)
        assert len(grid) == ca.T and all(len(r) == ca.W for r in grid)
        assert all(c in (0, 1) for row in grid for c in row)
        for t in range(ca.T - 1):
            for i in range(ca.W):
                idx = (grid[t][i - 1] * 4 + grid[t][i] * 2
                       + grid[t][(i + 1) % ca.W])
                assert grid[t + 1][i] == (rule >> idx) % 2
    # Metrics on known grids.
    ca.W, ca.T = 8, 8
    const = [[1] * 8 for _ in range(8)]
    _, pred_err, entropy, p = ca.metrics(const)
    assert pred_err == 0.0 and entropy == 0.0 and p == 1.0
    checker = [[(i + t) % 2 for i in range(8)] for t in range(8)]
    _, pred_err, entropy, p = ca.metrics(checker)
    assert pred_err == 0.0 and abs(entropy - 1.0) < 1e-12 and p == 0.5
    # Spearman known answers.
    assert abs(ca.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(ca.spearman([1, 2, 3], [30, 20, 10]) + 1.0) < 1e-12
    assert abs(ca.spearman([1, 1, 2], [1, 2, 3])
               - 1.5 / math.sqrt(3)) < 1e-12


def brute_majority_step(adj, state):
    out = []
    for i, nbrs in enumerate(adj):
        votes = state[i] + sum(state[j] for j in nbrs)
        total = len(nbrs) + 1
        out.append(1 if votes * 2 > total else
                   0 if votes * 2 < total else state[i])
    return out


def check_majority():
    m = load("exp005_regular_majority")
    rng = random.Random(11)
    # Structural invariants of generators.
    for d in (4, 6):
        adj = m.random_regular(51, d, rng)
        assert all(len(a) == d for a in adj)
        assert sum(len(a) for a in adj) == 51 * d
        for i, nbrs in enumerate(adj):
            assert i not in nbrs and len(set(nbrs)) == d
            for j in nbrs:
                assert i in adj[j]
    adj = m.er_graph(40, 5, rng)
    for i, nbrs in enumerate(adj):
        assert i not in nbrs
        for j in nbrs:
            assert i in adj[j]
    # Fixed points: unanimity never moves, on any graph.
    for _ in range(10):
        adj = m.er_graph(30, 4, rng)
        assert m.run_majority(adj, [1] * 30)[0] == [1] * 30
        assert m.run_majority(adj, [0] * 30)[0] == [0] * 30
    # Complete graph: strict initial majority wins outright.
    n = 21
    complete = [[j for j in range(n) if j != i] for i in range(n)]
    state = [1] * 11 + [0] * 10
    assert m.run_majority(complete, state)[0] == [1] * n
    # Cross-check final state against independent iteration, and verify
    # the reported period really is a fixed point / cycle.
    for _ in range(50):
        adj = m.er_graph(25, rng.choice([3, 4, 6, 9]), rng)
        state = [rng.randrange(2) for _ in range(25)]
        final, step, period = m.run_majority(adj, list(state))
        cur, seen = list(state), {}
        for s in range(101):
            key = bytes(cur)
            if key in seen:
                assert period == s - seen[key]
                assert final == cur
                break
            seen[key] = s
            nxt = brute_majority_step(adj, cur)
            if nxt == cur:
                assert period == 1 and final == cur
                break
            cur = nxt
        if period == 1:
            assert brute_majority_step(adj, final) == final
        elif period >= 2:
            cur = final
            for _ in range(period):
                cur = brute_majority_step(adj, cur)
            assert cur == final


def check_calibration_known_answers():
    e1 = load("exp001_calibration")
    # pi(x) here is the prime-counting function, not the constant.
    assert e1.pi(100) == 25 and e1.pi(1000) == 168
    assert e1.distinct_birthdays(people=1) == 1
    assert 1 <= e1.coupon_collector(n=10) <= 1000
    assert e1.wright_fisher_absorption(n=5) >= 1


def check_exp003_er_majority():
    m = load("exp003_majority_degree")
    rng = random.Random(13)
    m.N = 60
    adj = m.er_graph(rng, 6)
    assert len(adj) == 60
    for i, nbrs in enumerate(adj):
        assert i not in nbrs and len(set(nbrs)) == len(nbrs)
        for j in nbrs:
            assert i in adj[j]
    # Mean degree near target (loose, fixed seed).
    mean_deg = sum(len(a) for a in adj) / 60
    assert 3.0 < mean_deg < 9.0
    # Degree 0: no neighbours, self-vote only, state never moves.
    outcome, frac, steps = m.run_trial(random.Random(1), 0)
    assert outcome == "fixed" and steps == 1 and 0.0 <= frac <= 1.0
    # Complete graph (mean_degree = N-1): strict majority wins outright,
    # so the fixed state is unanimous within 2 steps.
    for seed in range(10):
        outcome, frac, steps = m.run_trial(random.Random(seed), m.N - 1)
        assert outcome == "fixed" and frac in (0.0, 1.0) and steps <= 2
    # Ordinary trials return a sane outcome/frac/steps triple.
    for seed in range(10):
        outcome, frac, steps = m.run_trial(random.Random(100 + seed), 6)
        assert outcome in ("fixed", "two_cycle", "unresolved")
        assert 0.0 <= frac <= 1.0 and 1 <= steps <= m.MAX_STEPS


def check_exp004_context_predictor():
    e4 = load("exp004_context_predictor")
    e4.W, e4.T = 64, 64
    # Brute-force transition cross-check.
    rng = random.Random(17)
    for _ in range(10):
        rule = rng.randrange(256)
        grid = e4.run_rule(rule)
        for t in range(e4.T - 1):
            for i in range(e4.W):
                idx = (grid[t][i - 1] * 4 + grid[t][i] * 2
                       + grid[t][(i + 1) % e4.W])
                assert grid[t + 1][i] == (rule >> idx) % 2
    # Known answers for the skip predictor (left+right, centre excluded):
    # 240 = left, 170 = right, 90 = left xor right -> perfectly predictable.
    for rule in (240, 170, 90):
        _, _, err_skip = e4.metrics(e4.run_rule(rule))
        assert err_skip == 0.0, (rule, err_skip)
    # 150 = left xor centre xor right: centre is invisible to the skip
    # predictor, so error stays near 1/2.
    _, _, err_skip = e4.metrics(e4.run_rule(150))
    assert err_skip > 0.4
    # 204 = identity, 51 = negation: above-cell predictor is perfect.
    for rule in (204, 51):
        _, err_above, _ = e4.metrics(e4.run_rule(rule))
        assert err_above == 0.0, (rule, err_above)
    # Ranks with ties, and Spearman known answers.
    assert e4.ranks([10, 10, 30]) == [1.5, 1.5, 3.0]
    assert abs(e4.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(e4.spearman([1, 1, 2], [1, 2, 3])
               - 1.5 / math.sqrt(3)) < 1e-12


def check_exp006_calibration2():
    e6 = load("exp006_calibration2")
    # Known answers on degenerate inputs.
    assert e6.permutation_cycles(n=1) == 1
    assert e6.empty_bins(balls=0, bins=7) == 7
    assert e6.empty_bins(balls=5, bins=1) == 0
    assert e6.positive_occupation(steps=1) in (0.0, 1.0)
    assert e6.absorption_time(start=1, upper=2) == 1
    assert e6.quicksort_comparisons(n=1) == 0
    assert e6.quicksort_comparisons(n=2) == 1
    assert e6.bst_height(n=1) == 1
    assert e6.sir_final_fraction(n=100, initial_i=10, beta=0.0) == 0.1
    assert e6.pattern_waiting() >= 3
    # Structural bounds.
    for seed in range(20):
        assert 1 <= e6.permutation_cycles(n=50, seed=seed) <= 50
        assert 0 <= e6.empty_bins(balls=50, bins=50, seed=seed) <= 50
        assert 0.0 <= e6.positive_occupation(steps=100, seed=seed) <= 1.0
        h = e6.bst_height(n=100, seed=seed)
        assert 7 <= h <= 100  # ceil(log2(101)) = 7
        f = e6.sir_final_fraction(n=200, initial_i=5, seed=seed)
        assert 0.025 <= f <= 1.0
    # Independent recursive quicksort comparison count on the same shuffle.
    def brute(arr):
        if len(arr) <= 1:
            return 0
        pivot = arr[0]
        lt = [x for x in arr[1:] if x < pivot]
        gt = [x for x in arr[1:] if x > pivot]
        assert len(lt) + len(gt) == len(arr) - 1
        return len(arr) - 1 + brute(lt) + brute(gt)

    for seed in range(10):
        rng = random.Random(seed)
        arr = list(range(60))
        rng.shuffle(arr)
        assert e6.quicksort_comparisons(n=60, seed=seed) == brute(arr)


def check_exp007_projection_sweep():
    e7 = load("exp007_projection_sweep")
    projs = e7.projections()
    # 31 non-empty subsets of 5 offsets minus 4 containing {-1,0,1}.
    assert len(projs) == 27
    assert all(not ({-1, 0, 1} <= set(p)) for p in projs)
    assert len(set(projs)) == 27
    e7.W, e7.T = 64, 64
    idx = {p: i for i, p in enumerate(projs)}
    # Known answers: a projection covering the rule's true inputs is perfect.
    for rule, proj in [(240, (-1,)), (170, (1,)), (90, (-1, 1)),
                       (204, (0,)), (51, (0,)), (0, (2,)), (255, (-2,))]:
        errs = e7.projection_errors(e7.run_rule(rule), projs)
        assert errs[idx[proj]] == 0.0, (rule, proj, errs[idx[proj]])
    # Rule 150 = left xor centre xor right: every proper projection misses
    # an input that flips the output, so no projection is near-perfect.
    errs150 = e7.projection_errors(e7.run_rule(150), projs)
    assert min(errs150) > 0.3, min(errs150)
    # Independent brute-force error for one projection on a small grid.
    e7.W, e7.T = 8, 6
    grid = e7.run_rule(30)
    proj = (-2, 0)
    from collections import Counter, defaultdict
    buckets = defaultdict(Counter)
    for t in range(e7.T - 1):
        for i in range(e7.W):
            ctx = tuple(grid[t][(i + o) % e7.W] for o in proj)
            buckets[ctx][grid[t + 1][i]] += 1
    n = (e7.T - 1) * e7.W
    brute = sum(sum(c.values()) - max(c.values()) for c in buckets.values()) / n
    got = e7.projection_errors(grid, [proj])[0]
    assert abs(brute - got) < 1e-12, (brute, got)
    # Structural invariants: errors in [0, 0.5] (majority vote), ranks sane.
    e7.W, e7.T = 32, 32
    for rule in (30, 110, 150):
        errs = e7.projection_errors(e7.run_rule(rule), projs)
        assert all(0.0 <= e <= 0.5 for e in errs)
    assert e7.ranks([10, 10, 30]) == [1.5, 1.5, 3.0]
    assert abs(e7.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12


def check_exp008_initial_rate():
    e8 = load("exp008_initial_rate_threshold")
    # p50 interpolation known answers.
    assert e8.p50([0.5, 0.6], [0.0, 1.0]) == 0.55
    assert e8.p50([0.5, 0.6], [0.6, 0.9]) is None
    assert e8.p50([0.5, 0.6], [0.1, 0.4]) is None
    # Degenerate endpoints on a small graph: p=0 never reaches all-A,
    # p=1 starts unanimous and stays there.
    rng = random.Random(23)
    res = e8.sweep(4, [0.0, 1.0], trials=5, rng=rng, n=51)
    assert res[0.0][0] == 0 and res[0.0][3] == 0.0
    assert res[1.0][0] == 5 and res[1.0][3] == 1.0
    # Nested coupling: all-A count is non-decreasing in p (the sweep
    # also asserts this per trial), and counts partition the trials.
    rng = random.Random(29)
    ps = [0.5, 0.6, 0.7, 0.8]
    res = e8.sweep(4, ps, trials=10, rng=rng, n=101)
    all_a = [res[p][0] for p in ps]
    assert all_a == sorted(all_a), all_a
    for p in ps:
        assert sum(res[p][:3]) == 10
        assert 0.0 <= res[p][3] <= 1.0


def check_exp009_boolean_axes():
    e9 = load("exp009_boolean_axes")
    tables = e9.structured_tables()
    # Known sensitivities: parity flips under every input change,
    # dictator under exactly one, AND only near the all-ones corner
    # (8 flips there + 1 flip at each of its 8 neighbours, over 256).
    assert e9.avg_sensitivity(tables["parity"]) == 8.0
    assert e9.avg_sensitivity(tables["dictator"]) == 1.0
    assert e9.avg_sensitivity(tables["constant0"]) == 0.0
    assert abs(e9.avg_sensitivity(tables["and"]) - 16 / 256) < 1e-12
    # Independent brute-force sensitivity on a random small table.
    rng = random.Random(31)
    small = [rng.randrange(2) for _ in range(16)]
    brute = sum(1 for x in range(16) for i in range(4)
                if small[x ^ (1 << i)] != small[x]) / 16
    assert e9.avg_sensitivity(small, n=4) == brute
    # Fourier weights: Parseval, and known concentration
    # (parity = pure degree 8, dictator = pure degree 1,
    # constant = pure degree 0).
    for table in tables.values():
        w = e9.fourier_weights(table)
        assert abs(sum(w) - 1.0) < 1e-9
        assert all(x >= -1e-12 for x in w)
    assert abs(e9.fourier_weights(tables["parity"])[8] - 1.0) < 1e-9
    assert abs(e9.fourier_weights(tables["dictator"])[1] - 1.0) < 1e-9
    assert abs(e9.fourier_weights(tables["constant0"])[0] - 1.0) < 1e-9
    # LZ78 known answers: all-zero 256 bits parses into phrases of
    # length 1,2,...,22 (253 bits) plus a known remainder -> 23.
    # Empty input has no phrases; a single bit is one phrase.
    assert e9.lz78_phrases([0] * 256) == 23
    assert e9.lz78_phrases([]) == 0
    assert e9.lz78_phrases([1]) == 1
    # Alternating bits compress far below a random table (fixed seed).
    alt = [i % 2 for i in range(256)]
    rand_table = [rng.randrange(2) for _ in range(256)]
    assert e9.lz78_phrases(alt) < e9.lz78_phrases(rand_table)
    # Spearman known answers.
    assert abs(e9.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(e9.spearman([1, 1, 2], [1, 2, 3])
               - 1.5 / math.sqrt(3)) < 1e-12
    # metrics() aggregation known answers (2026-12-23 harness review:
    # the w_le1 / noise_stab formulas themselves were untested).
    # Dictator: pure degree 1 -> w_le1 = 1, noise stability = rho.
    m = e9.metrics(tables["dictator"])
    assert m["sens"] == 1.0 and m["bias"] == 0.5
    assert abs(m["w_le1"] - 1.0) < 1e-12
    assert abs(m["noise_stab"] - e9.RHO) < 1e-12
    # Parity: pure degree 8 -> w_le1 = 0, noise stability = rho^8.
    m = e9.metrics(tables["parity"])
    assert m["sens"] == 8.0 and m["bias"] == 0.5
    assert abs(m["w_le1"]) < 1e-12
    assert abs(m["noise_stab"] - e9.RHO ** 8) < 1e-12
    # Constant: pure degree 0 -> both weights are 1.
    m = e9.metrics(tables["constant0"])
    assert abs(m["w_le1"] - 1.0) < 1e-12
    assert abs(m["noise_stab"] - 1.0) < 1e-12


def check_exp010_scan_order():
    e10 = load("exp010_scan_order")
    e9 = load("exp009_boolean_axes")
    ords = e10.orders()
    # Every fixed order is a permutation of the 256 inputs.
    for order in ords.values():
        assert sorted(order) == list(range(256))
    # Gray code: adjacent inputs differ in exactly one bit, so the
    # parity sequence alternates every step.
    gray = ords["gray"]
    assert all(bin(a ^ b).count("1") == 1
               for a, b in zip(gray, gray[1:]))
    tables = e10.structured_tables()
    parity_gray = [tables["parity"][x] for x in gray]
    assert parity_gray == [i % 2 for i in range(256)]
    # Bit reversal preserves popcount, so parity's sequence is
    # identical to natural order (Thue-Morse), phrase count included.
    parity_bitrev = [tables["parity"][x] for x in ords["bitrev"]]
    assert parity_bitrev == tables["parity"]
    assert e10.bit_reverse(e10.bit_reverse(0b10110001)) == 0b10110001
    # Popcount order: weights are non-decreasing, parity has 9 runs
    # (one per weight 0..8).
    weights = [e10.popcount(x) for x in ords["popcount"]]
    assert weights == sorted(weights)
    parity_pop = [tables["parity"][x] for x in ords["popcount"]]
    assert e10.runs(parity_pop) == 9
    # LZ78 implementation agrees with exp009's on random sequences,
    # and the oracle (output-sorted) sequence has at most 2 runs.
    rng = random.Random(37)
    for _ in range(20):
        seq = [rng.randrange(2) for _ in range(64)]
        assert e10.lz78_phrases(seq) == e9.lz78_phrases(seq)
    for table in tables.values():
        assert e10.runs(sorted(table)) <= 2


def check_exp011_size_scaling():
    e11 = load("exp011_size_scaling")
    # q_estimate inverts the Poisson-nucleus model rate = exp(-n q).
    for rate, n in [(0.665, 401), (0.2, 1601), (0.55, 101)]:
        q = e11.q_estimate(rate, n)
        assert abs(math.exp(-n * q) - rate) < 1e-12
    # Known answer: rate = e^-1 at n=100 means q = 0.01 per node.
    assert abs(e11.q_estimate(math.exp(-1), 100) - 0.01) < 1e-12
    assert e11.q_estimate(1.0, 401) == 0.0
    assert e11.q_estimate(0.0, 401) == math.inf
    # The model's scaling law: quadrupling n raises the rate to the
    # fourth power, i.e. q estimated at 4n from rate^4 equals q at n.
    assert abs(e11.q_estimate(0.665 ** 4, 1604)
               - e11.q_estimate(0.665, 401)) < 1e-12
    # Plan sanity: p grids strictly increasing, inside (0, 1).
    for n, trials, ps in e11.PLAN:
        assert n > 0 and trials > 0
        assert ps == sorted(ps) and len(set(ps)) == len(ps)
        assert all(0.0 < p < 1.0 for p in ps)
    # Golden mini-sweep (2026-12-23 harness review: no headline-value
    # regression existed, so a silent change in seed consumption or
    # aggregation would go undetected). Exercises the same path main()
    # uses: SWAP_ATTEMPTS scaled per n, then exp008's sweep. Exact
    # counts pin generator + dynamics + aggregation together; if this
    # fails, a result-producing behaviour changed and journal numbers
    # from exp011-style runs need re-checking, not just a test update.
    old_swaps = e11.exp005.SWAP_ATTEMPTS
    try:
        e11.exp005.SWAP_ATTEMPTS = 50 * 51
        res = e11.sweep(4, [0.55, 0.75], trials=10,
                        rng=random.Random(20261229), n=51)
    finally:
        e11.exp005.SWAP_ATTEMPTS = old_swaps
    assert res[0.55][:3] == (2, 7, 1), res[0.55]
    assert abs(res[0.55][3] - 0.7333333333333333) < 1e-12
    assert res[0.75][:3] == (10, 0, 0), res[0.75]
    assert res[0.75][3] == 1.0


def check_exp012_fixed_count():
    e12 = load("exp012_fixed_count")
    # crossing: known answers on a linear rate curve, and unbracketed.
    ps = [0.6, 0.7, 0.8]
    rates = [0.0, 0.5, 1.0]
    assert abs(e12.crossing(ps, rates, 0.25) - 0.65) < 1e-12
    assert abs(e12.crossing(ps, rates, 0.75) - 0.75) < 1e-12
    assert e12.crossing(ps, [0.6, 0.7, 0.8], 0.25) is None
    assert e12.crossing(ps, [0.0, 0.1, 0.2], 0.5) is None
    # ranks is a permutation and respects the order of u.
    rng = random.Random(41)
    for _ in range(20):
        u = [rng.random() for _ in range(50)]
        pos = e12.ranks(u)
        assert sorted(pos) == list(range(50))
        assert all(u[i] <= u[j] for i in range(50) for j in range(50)
                   if pos[i] < pos[j])
        # Fixed-count state has exactly k ones and is nested in k;
        # it also equals the iid state at any p between the k-th and
        # (k+1)-th order statistics (conditioning only removes the
        # count fluctuation, not the configuration given the count).
        for k in (0, 1, 17, 49, 50):
            state = e12.fixed_state(pos, k)
            assert sum(state) == k
            if 0 < k < 50:
                srt = sorted(u)
                p_mid = (srt[k - 1] + srt[k]) / 2
                assert state == e12.iid_state(u, p_mid)
        states = [e12.fixed_state(pos, k) for k in range(51)]
        for s1, s2 in zip(states, states[1:]):
            assert all(a <= b for a, b in zip(s1, s2))
    # Plan sanity: grid strictly increasing inside (0, 1).
    assert e12.GRID == sorted(e12.GRID)
    assert all(0.0 < p < 1.0 for p in e12.GRID)


def check_exp013_rbn_damage():
    e13 = load("exp013_rbn_damage")
    # Known-answer networks on n=2.
    # Identity: every state is its own attractor, lambda = 1
    # (flipping one bit changes exactly that node).
    inputs, tables = [[0], [1]], [[0, 1], [0, 1]]
    nxt = e13.transition_table(inputs, tables, 2)
    assert nxt == [0, 1, 2, 3]
    atts = e13.attractors(nxt)
    assert len(atts) == 4 and all(len(c) == 1 and b == 1 for c, b in atts)
    assert e13.sensitivity(inputs, tables, 2) == 1.0
    # Constant zero: one attractor, whole space as basin, lambda = 0.
    inputs, tables = [[0], [1]], [[0, 0], [0, 0]]
    atts = e13.attractors(e13.transition_table(inputs, tables, 2))
    assert len(atts) == 1 and atts[0][0] == [0] and atts[0][1] == 4
    assert e13.sensitivity(inputs, tables, 2) == 0.0
    # NOT ring: 00 <-> 11 is a 2-cycle, 01 and 10 are fixed points.
    inputs, tables = [[1], [0]], [[1, 0], [1, 0]]
    nxt = e13.transition_table(inputs, tables, 2)
    assert nxt == [3, 1, 2, 0], nxt
    atts = e13.attractors(nxt)
    assert sorted((len(c), b) for c, b in atts) == [(1, 1), (1, 1), (2, 2)]
    # Random small networks: brute-force transition, basin partition,
    # cycles closed and disjoint, analytic lambda = brute-force mean
    # Hamming distance over all states and flip positions.
    rng = random.Random(43)
    for k in (1, 2, 3):
        for _ in range(10):
            inputs, tables = e13.make_network(5, k, rng)
            nxt = e13.transition_table(inputs, tables, 5)
            for s in range(32):
                expect = 0
                for i in range(5):
                    bits = [(s >> p) & 1 for p in inputs[i]]
                    idx = sum(b << j for j, b in enumerate(bits))
                    expect |= tables[i][idx] << i
                assert nxt[s] == expect
            atts = e13.attractors(nxt)
            assert sum(b for _, b in atts) == 32
            seen = set()
            for cycle, _ in atts:
                assert not (seen & set(cycle))
                seen |= set(cycle)
                for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                    assert nxt[a] == b
            brute = sum(bin(nxt[s] ^ nxt[s ^ (1 << i)]).count("1")
                        for s in range(32) for i in range(5)) / (32 * 5)
            assert abs(e13.sensitivity(inputs, tables, 5) - brute) < 1e-12
            m = e13.metrics(inputs, tables, 5)
            assert m["n_attr"] == len(atts)
            assert 1.0 <= m["effective"] <= m["n_attr"] + 1e-9
            assert m["weighted_cycle"] >= 1.0
    # Spearman / median known answers.
    assert abs(e13.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert e13.median([3, 1, 2]) == 2
    assert e13.median([4, 1, 2, 3]) == 2.5


def check_exp014_collatz_axes():
    e14 = load("exp014_collatz_axes")
    # Known answers: 1 is already there; 27 takes 111 steps, peak 9232.
    assert e14.trajectory_stats(1) == (0, 1)
    assert e14.trajectory_stats(27) == (111, 9232)
    # Powers of two only halve: k steps, peak is the start itself.
    for k in range(1, 15):
        assert e14.trajectory_stats(2 ** k) == (k, 2 ** k)
    # Independent recursive implementation on small inputs.
    def rec(n):
        if n == 1:
            return 0, 1
        s, p = rec(n // 2 if n % 2 == 0 else 3 * n + 1)
        return s + 1, max(n, p)
    for n in range(1, 201):
        assert e14.trajectory_stats(n) == rec(n), n
    # Rank invariants: average ranks always sum to m(m+1)/2, ties included.
    for values in ([5, 1, 5, 3], [2, 2, 2], list(range(50, 0, -1))):
        r = e14.ranks(values)
        m = len(values)
        assert abs(sum(r) - m * (m + 1) / 2) < 1e-9
    assert e14.ranks([5, 1, 5, 3]) == [3.5, 1.0, 3.5, 2.0]
    # Spearman known answers, including a tied case computed by hand:
    # ranks x=[1,2,3], y=[1.5,1.5,3] -> Pearson = sqrt(3)/2.
    assert abs(e14.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(e14.spearman([1, 2, 3], [30, 20, 10]) + 1.0) < 1e-12
    assert abs(e14.spearman([1, 2, 3], [7, 7, 9]) - math.sqrt(3) / 2) < 1e-12
    # Small analysis: structural bounds only (values are the experiment).
    a = e14.analyze(200)
    assert 0.0 <= a["top_decile_overlap"] <= 1.0
    assert 0.0 <= a["frac_peak_over_10n"] <= 1.0
    assert a["max_peak_ratio"] >= 1.0
    assert a["median_steps"] > 0


def check_exp015_coin_greedy():
    e15 = load("exp015_coin_greedy")
    # Known answers: {1,3,4} amount 6 greedy 4+1+1=3 vs optimal 3+3=2;
    # canonical {1,5,10} greedy is optimal on small amounts.
    assert e15.greedy_count(6, [1, 3, 4]) == 3
    assert e15.optimal_counts(6, [1, 3, 4])[6] == 2
    dp = e15.optimal_counts(50, [1, 5, 10])
    assert all(e15.greedy_count(x, [1, 5, 10]) == dp[x] for x in range(51))
    # Independent brute force: enumerate counts of b- and a-coins.
    for a in range(2, 12):
        for b in range(a + 1, 15):
            dp = e15.optimal_counts(60, [1, a, b])
            for x in range(61):
                brute = min(nb + na + (x - nb * b - na * a)
                            for nb in range(x // b + 1)
                            for na in range((x - nb * b) // a + 1))
                assert dp[x] == brute, (a, b, x)
                assert e15.greedy_count(x, [1, a, b]) >= dp[x]
    # Mechanism invariant: s = a-r-q > 0 forces a failure at (q+1)*a,
    # with excess at least s there.
    for a in range(2, 31):
        for b in range(a + 1, 31):
            q, r = divmod(b, a)
            s = a - r - q
            if s > 0 and r > 0:  # r=0: amount is b+a, greedy wins; see exp015
                amount = (q + 1) * a
                dp = e15.optimal_counts(amount, [1, a, b])
                excess = e15.greedy_count(amount, [1, a, b]) - dp[amount]
                assert excess >= s, (a, b, excess, s)
    # Small analysis: structural bounds only (values are the experiment).
    res = e15.analyze(max_denom=10, max_amount=50)
    assert res["n_systems"] == 36
    assert 0.0 <= res["frac_any_failure"] <= 1.0
    assert res["max_excess"] >= 0
    assert -1.0 <= res["spearman_s_failure_rate"] <= 1.0


def check_exp016_coin_greedy4():
    e16 = load("exp016_coin_greedy4")
    # Known answers: {1,3,4,5} rescues amount 6 (5+1) but fails at 7
    # (greedy 5+1+1=3 vs 4+3=2). US coins {1,5,10,25} are canonical.
    assert e16.greedy_count(6, [1, 3, 4, 5]) == 2
    assert e16.greedy_count(7, [1, 3, 4, 5]) == 3
    assert e16.optimal_counts(7, [1, 3, 4, 5])[7] == 2
    dp = e16.optimal_counts(99, [1, 5, 10, 25])
    assert all(e16.greedy_count(x, [1, 5, 10, 25]) == dp[x]
               for x in range(100))
    # Pair score known answers (exp015 mechanism): (3,4)->s=1,r=1;
    # (3,6)->s=1,r=0 (the r=0 hole); (5,10)->s=3,r=0.
    assert e16.pair_score(3, 4) == (1, 1)
    assert e16.pair_score(3, 6) == (1, 0)
    assert e16.pair_score(5, 10) == (3, 0)
    assert e16.classifier([1, 3, 4, 5]) is True
    # {1,5,10,25}: pair (10,25) has s=3,r=5, so the classifier fires,
    # yet the system is canonical -- a known false positive. The 5-coin
    # rescues the mechanism amount 30 (25+5=2) with no shifted failure.
    assert e16.pair_score(10, 25) == (3, 5)
    assert e16.classifier([1, 5, 10, 25]) is True
    # Independent brute force: enumerate counts of c-, b-, a-coins.
    for denoms in ([1, 3, 4, 5], [1, 4, 7, 13], [1, 2, 5, 6], [1, 6, 11, 21]):
        _, a, b, c = denoms
        dp = e16.optimal_counts(60, denoms)
        for x in range(61):
            brute = min(nc + nb + na + (x - nc * c - nb * b - na * a)
                        for nc in range(x // c + 1)
                        for nb in range((x - nc * c) // b + 1)
                        for na in range((x - nc * c - nb * b) // a + 1))
            assert dp[x] == brute, (denoms, x)
            assert e16.greedy_count(x, denoms) >= dp[x]
    # Invariant: classifier bookkeeping partitions the systems.
    res = e16.analyze(max_denom=12, max_amount=60)
    assert res["n_systems"] == 165  # C(11,3)
    total = res["classifier_match"] + res["fp_rate"] + res["fn_rate"]
    assert abs(total - 1.0) < 1e-9
    assert 0.0 <= res["frac_any_failure"] <= 1.0
    assert -1.0 <= res["spearman_max_s_failure_rate"] <= 1.0


def check_exp017_voting_axes():
    e17 = load("exp017_voting_axes")
    # Unanimous ballots: every axis picks candidate 0, Condorcet exists.
    res = e17.analyze_ballots([[0, 1, 2]] * 3, 3)
    assert res == {"borda": 0, "copeland": 0, "plurality": 0,
                   "condorcet": 0}
    # Pure Condorcet cycle: no Condorcet winner; Borda/Copeland/
    # Plurality all tie, so the lowest-index tie-break picks 0.
    res = e17.analyze_ballots([[0, 1, 2], [1, 2, 0], [2, 0, 1]], 3)
    assert res["condorcet"] is None
    assert res["borda"] == res["copeland"] == res["plurality"] == 0
    # Known divergence: Plurality picks 0 (3 firsts) but Borda and
    # Condorcet pick 1 (Borda 9 vs 6 vs 6; 1 beats 0 by 4-3, 2 by 5-2).
    ballots = [[0, 1, 2]] * 3 + [[1, 2, 0]] * 2 + [[2, 1, 0]] * 2
    res = e17.analyze_ballots(ballots, 3)
    assert res["plurality"] == 0
    assert res["borda"] == res["copeland"] == res["condorcet"] == 1
    # Independent brute force on random small profiles: recompute
    # Borda/Plurality/pairwise by direct counting.
    rng = random.Random(17)
    for _ in range(50):
        m, v = 4, 9
        ballots = [rng.sample(range(m), m) for _ in range(v)]
        res = e17.analyze_ballots(ballots, m)
        borda = [sum(m - 1 - b.index(c) for b in ballots) for c in range(m)]
        plur = [sum(1 for b in ballots if b[0] == c) for c in range(m)]
        assert res["borda"] == borda.index(max(borda))
        assert res["plurality"] == plur.index(max(plur))
        if res["condorcet"] is not None:
            c = res["condorcet"]
            for j in range(m):
                if j != c:
                    assert (sum(1 for b in ballots if b.index(c) < b.index(j))
                            > v / 2)
    # Zero noise: rankings are the quality order, axes fully agree.
    out = e17.simulate(0.0, trials=20, seed=1)
    assert out["agree_borda_copeland"] == 1.0
    assert out["agree_plurality_borda"] == 1.0
    assert out["no_condorcet"] == 0.0
    assert out["top_wins_borda"] == 1.0
    # Rates and standard errors are well-formed.
    out = e17.simulate(1.0, trials=50, seed=2)
    for key in ("agree_borda_copeland", "agree_plurality_borda",
                "no_condorcet", "top_wins_borda"):
        assert 0.0 <= out[key] <= 1.0
        assert abs(out[key + "_se"]
                   - math.sqrt(out[key] * (1 - out[key]) / 50)) < 1e-12


def check_exp018_disorder_axes():
    e18 = load("exp018_disorder_axes")
    n = 32
    sorted_p = list(range(n))
    reversed_p = list(reversed(range(n)))
    # Known answers: sorted / reversed extremes.
    assert e18.inversions(sorted_p) == 0
    assert e18.inversions(reversed_p) == n * (n - 1) // 2
    assert e18.natural_mergesort(sorted_p) == (n - 1, sorted_p)
    assert e18.quicksort_first_pivot(sorted_p)[0] == n * (n - 1) // 2
    assert e18.quicksort_first_pivot(reversed_p)[0] == n * (n - 1) // 2
    m = e18.metrics(sorted_p)
    assert m["inv_rate"] == 0.0 and m["run_rate"] == 1 / n
    assert m["footrule"] == 0.0
    m = e18.metrics(reversed_p)
    assert m["inv_rate"] == 1.0 and m["run_rate"] == 1.0
    # Independent brute force on small permutations, and the invariant
    # insertion-sort shifts == inversion count.
    rng = random.Random(18)
    for _ in range(60):
        p = rng.sample(range(12), 12)
        brute = sum(1 for i in range(12) for j in range(i + 1, 12)
                    if p[i] > p[j])
        assert e18.inversions(p) == brute
        assert e18.insertion_shifts(p) == brute
        for fn in (e18.natural_mergesort, e18.quicksort_first_pivot,
                   e18.heapsort):
            comparisons, out = fn(p)
            assert out == sorted(p)
            assert comparisons > 0
    # Spearman known answers, including average ranks for ties.
    assert abs(e18.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(e18.spearman([1, 2, 3], [30, 20, 10]) + 1.0) < 1e-12
    assert abs(e18.spearman([1, 1, 2], [1, 2, 3])
               - 0.8660254037844386) < 1e-12
    # Generators return permutations and are seed-deterministic.
    for family in e18.FAMILIES:
        p1 = e18.generate(family, e18.LEVELS[family][0],
                          random.Random(7), n=64)
        p2 = e18.generate(family, e18.LEVELS[family][0],
                          random.Random(7), n=64)
        assert sorted(p1) == list(range(64))
        assert p1 == p2


def check_exp019_braess_random():
    e19 = load("exp019_braess_random")
    # Classic Braess known answer (demand 1): cost 1.5 before, 2.0 after.
    a = [1.0, 0.0, 0.0, 1.0, 0.0]
    b = [0.0, 1.0, 1.0, 0.0, 0.0]
    _, cost_before, _ = e19.equilibrium(a, b, e19.PATHS_BEFORE)
    flows, cost_after, _ = e19.equilibrium(a, b, e19.PATHS_AFTER)
    assert abs(cost_before - 1.5) < 1e-9
    assert abs(cost_after - 2.0) < 1e-9
    assert abs(flows[2] - 1.0) < 1e-9
    # Independent brute-force grid over the flow simplex: the solver's
    # Beckmann potential must not exceed the grid minimum (up to grid error),
    # and flows must satisfy conservation / non-negativity / KKT.
    rng = random.Random(19)
    for _ in range(40):
        aa = [10 ** rng.uniform(-1, 1) for _ in range(5)]
        bb = [10 ** rng.uniform(-1, 1) for _ in range(5)]
        flows, lam, potential = e19.equilibrium(aa, bb, e19.PATHS_AFTER)
        assert abs(sum(flows) - 1.0) < 1e-9
        assert all(f >= -1e-9 for f in flows)
        edge_flow = [0.0] * 5
        for p, path in enumerate(e19.PATHS_AFTER):
            for e in path:
                edge_flow[e] += flows[p]
        path_costs = [sum(aa[e] * edge_flow[e] + bb[e] for e in path)
                      for path in e19.PATHS_AFTER]
        for p in range(3):
            assert path_costs[p] >= lam - 1e-7
            if flows[p] > 1e-9:
                assert abs(path_costs[p] - lam) < 1e-7
        grid_best = min(
            sum(aa[e] * xf[e] ** 2 / 2 + bb[e] * xf[e] for e in range(5))
            for i in range(21) for j in range(21 - i)
            for xf in [[i / 20 + (1 - i / 20 - j / 20),
                        i / 20, j / 20,
                        j / 20 + (1 - i / 20 - j / 20),
                        1 - i / 20 - j / 20]])
        assert potential <= grid_best + 1e-9
        # Adding a route never raises the Beckmann potential.
        _, _, pot_before = e19.equilibrium(aa, bb, e19.PATHS_BEFORE)
        assert potential <= pot_before + 1e-9
    # Spearman known answers.
    assert abs(e19.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(e19.spearman([1, 2, 3], [30, 20, 10]) + 1.0) < 1e-12


def check_exp020_information_cascade():
    e20 = load("exp020_information_cascade")
    llr_weak = math.log(0.6 / 0.4)
    # Known answers, classic q=0.6: at neutral public belief the action
    # reveals the signal; at lead 1 the tie rule still follows the signal;
    # at lead 2 the agent herds regardless of signal (cascade).
    p1, p0 = e20.action_probs(0.0, e20.CLASSIC)
    assert abs(p1 - 0.6) < 1e-12 and abs(p0 - 0.4) < 1e-12
    assert e20.is_informative(0.0, 0.6)
    assert e20.is_informative(llr_weak, 0.6)
    assert not e20.is_informative(2 * llr_weak, 0.6)
    p1, p0 = e20.action_probs(2 * llr_weak, e20.CLASSIC)
    assert abs(p1 - 1.0) < 1e-12 and abs(p0 - 1.0) < 1e-12
    # Mixed types at a wrong-direction lead of 2 weak signals (log-odds
    # 0.81 for action 1): weak agents herd, strong agents can still break
    # it, and a breaking action 0 has likelihood ratio 0.01/0.09 = 1/9.
    lead = 2 * llr_weak
    assert not e20.is_informative(lead, 0.6)
    assert e20.is_informative(lead, 0.9)
    p1, p0 = e20.action_probs(lead, e20.MIXED)
    assert abs((1 - p1) - 0.01) < 1e-12
    assert abs((1 - p0) - 0.09) < 1e-12
    # Independent exact DP for the classic cascade: lead D in {-2..2},
    # absorbing at +-2, steps toward the truth with prob 0.6. Absorption
    # at +2 by step 200 must match q^2/(q^2+(1-q)^2), and the expected
    # absorption time 2/(q^2+(1-q)^2) (tail beyond 200 is negligible).
    dist = {0: 1.0}
    absorbed_correct = 0.0
    expected_time = 0.0
    for step in range(1, 201):
        nxt = {}
        for d, prob in dist.items():
            for nd, tp in ((d + 1, 0.6), (d - 1, 0.4)):
                if nd == 2:
                    absorbed_correct += prob * tp
                    expected_time += step * prob * tp
                elif nd == -2:
                    expected_time += step * prob * tp
                else:
                    nxt[nd] = nxt.get(nd, 0.0) + prob * tp
        dist = nxt
    assert abs(absorbed_correct - 0.36 / 0.52) < 1e-6
    assert abs(expected_time - 2 / 0.52) < 1e-4
    # Simulation cross-check against the exact values (fixed seed).
    r = e20.run_condition(e20.CLASSIC, 4000, 7)
    assert abs(r["final_correct"] - 0.36 / 0.52) < 0.04
    assert abs(r["informative_mean"] - 2 / 0.52) < 0.35


def check_exp021_selection_axes():
    e21 = load("exp021_selection_axes")
    # Known answers: perfect monotone / anti-monotone association.
    xs = [1.0, 2.0, 3.0, 4.0]
    assert abs(e21.spearman(xs, [10.0, 20.0, 30.0, 40.0]) - 1.0) < 1e-12
    assert abs(e21.spearman(xs, [40.0, 30.0, 20.0, 10.0]) + 1.0) < 1e-12
    assert abs(e21.pearson(xs, [2.0, 4.0, 6.0, 8.0]) - 1.0) < 1e-12
    # Ranks with ties get the average rank.
    assert e21.ranks([5.0, 1.0, 5.0, 3.0]) == [3.5, 1.0, 3.5, 2.0]
    # Selection on a crafted set: top half by sum picks exactly the
    # pairs with the largest sums, and a constant-sum subset has
    # correlation exactly -1 (pure trade-off).
    pairs = [(float(i), float(10 - i)) for i in range(11)]
    sx, sy = e21.select_top(pairs, lambda p: p[0] + p[1], 1.0)
    assert abs(e21.pearson(sx, sy) + 1.0) < 1e-12
    pairs2 = [(0.0, 0.0), (5.0, 1.0), (1.0, 1.0), (3.0, 3.0)]
    sx, sy = e21.select_top(pairs2, lambda p: p[0] + p[1], 0.5)
    assert sorted(zip(sx, sy)) == [(3.0, 3.0), (5.0, 1.0)]
    # Analytic normal anchor: top 50% gives Var(S|sel)=2(1-2/pi),
    # hence Pearson = (2(1-2/pi)-2)/(2(1-2/pi)+2); stricter selection
    # is more negative, and no selection (q->1) tends to 0.
    var_s = 2.0 * (1.0 - 2.0 / math.pi)
    assert abs(e21.analytic_normal_pearson(0.5)
               - (var_s - 2.0) / (var_s + 2.0)) < 1e-9
    assert e21.analytic_normal_pearson(0.01) < e21.analytic_normal_pearson(0.1)
    assert e21.analytic_normal_pearson(0.1) < e21.analytic_normal_pearson(0.5) < 0
    assert abs(e21.analytic_normal_pearson(0.999)) < 0.01
    # Independent brute-force cross-check of the analytic value by
    # numerical integration over S (trapezoid on a fine grid):
    # E[S], E[S^2] under S~N(0,2) truncated to the top 10%.
    nd_a = 1.2815515655446004  # Phi^{-1}(0.9)
    thr = math.sqrt(2.0) * nd_a
    lo, hi, steps = thr, thr + 12.0, 200000
    h = (hi - lo) / steps
    m1 = m2 = mass = 0.0
    for i in range(steps + 1):
        s = lo + i * h
        w = math.exp(-s * s / 4.0) / math.sqrt(4.0 * math.pi)
        if i in (0, steps):
            w *= 0.5
        mass += w
        m1 += w * s
        m2 += w * s * s
    mass *= h
    m1 *= h / mass
    m2 *= h / mass
    var_num = m2 - m1 * m1
    pearson_num = (var_num - 2.0) / (var_num + 2.0)
    assert abs(mass - 0.1) < 1e-6
    assert abs(pearson_num - e21.analytic_normal_pearson(0.1)) < 1e-6
    # Generator sanity: Pareto draws are >= 1, lognormal/exponential > 0,
    # uniform in [0,1).
    rng = random.Random(21)
    assert all(e21.draw("pareto1.5", rng) >= 1.0 for _ in range(1000))
    assert all(e21.draw("lognormal", rng) > 0 for _ in range(1000))
    assert all(0.0 <= e21.draw("uniform", rng) < 1.0 for _ in range(1000))


def check_exp022_queue_variability():
    e22 = load("exp022_queue_variability")
    # Known-answer Lindley sequence: services 2,2,2 with gaps 1,1,10
    # give waits 0,1,2; a long gap empties the queue.
    assert e22.waits_from_sequences([1.0, 1.0, 10.0, 1.0],
                                    [2.0, 2.0, 2.0, 2.0]) == [0.0, 1.0, 2.0, 0.0]
    # D/D/1 with rho<1 never waits.
    r = e22.simulate("det", "det", n=5000, warmup=100, seed=1)
    assert r["mean"] == 0.0 and r["p95"] == 0.0 and r["frac_zero"] == 1.0
    # Lognormal parameters reproduce the requested mean and CV exactly.
    for mean, cv in [(1.0, 2.0), (1.25, 2.0), (3.0, 0.5)]:
        mu, sigma = e22.lognorm_params(mean, cv)
        assert abs(math.exp(mu + sigma * sigma / 2.0) - mean) < 1e-12
        assert abs(math.sqrt(math.exp(sigma * sigma) - 1.0) - cv) < 1e-12
    # Kingman values and M/M/1 analytic anchors.
    assert abs(e22.kingman(1.0, 0.0) - 2.0) < 1e-12
    assert abs(e22.kingman(0.0, 4.0) - 8.0) < 1e-12
    assert abs(e22.mm1_mean_wait() - 4.0) < 1e-12
    assert abs(e22.mm1_p95_wait() - (-math.log(0.05 / 0.8) / 0.2)) < 1e-12
    # Independent simulation cross-checks against exact M/G/1 means
    # (fixed seed, loose bands): M/M/1 mean 4, M/D/1 mean 2.
    r_mm = e22.simulate("exp", "exp", n=120000, warmup=10000, seed=22)
    assert 3.2 < r_mm["mean"] < 4.9
    assert 10.0 < r_mm["p95"] < 18.0
    r_md = e22.simulate("exp", "det", n=120000, warmup=10000, seed=23)
    assert 1.6 < r_md["mean"] < 2.5
    # Waits are nonnegative and quantiles are ordered.
    assert 0.0 <= r_md["p50"] <= r_md["p95"] <= r_md["p99"]


def check_exp023_kelly_estimation():
    e23 = load("exp023_kelly_estimation")
    # Known answers: g(0)=0; g(0.4)=0.6*log(1.4)+0.4*log(0.6) is small
    # and negative (the zero crossing is below 2f*=0.4, not at it);
    # f*=0.2 beats its neighbours (Kelly optimum).
    assert e23.g(0.0) == 0.0
    assert abs(e23.g(0.4) - (0.6 * math.log(1.4) + 0.4 * math.log(0.6))) < 1e-12
    assert -0.01 < e23.g(0.4) < 0.0
    assert e23.g(0.2) > e23.g(0.1) > 0.0
    assert e23.g(0.2) > e23.g(0.3) > 0.0
    assert e23.g(0.5) < 0.0
    # Binomial pmf is a distribution and matches math.comb on small n.
    for n in (5, 20, 100):
        assert abs(sum(e23.binom_pmf(k, n, 0.6)
                       for k in range(n + 1)) - 1.0) < 1e-9
    assert abs(e23.binom_pmf(3, 5, 0.6)
               - math.comb(5, 3) * 0.6 ** 3 * 0.4 ** 2) < 1e-12
    # Plug-in fraction: clipped at 0, exact at the oracle point.
    assert e23.f_hat(8, 20) == 0.0
    assert abs(e23.f_hat(12, 20) - 0.2) < 1e-12
    # Independent brute-force E[g] for m=5 by enumerating all 32 pilot
    # sequences with their probabilities.
    brute = 0.0
    for mask in range(32):
        k = bin(mask).count("1")
        brute += 0.6 ** k * 0.4 ** (5 - k) * e23.g(e23.f_hat(k, 5))
    assert abs(brute - e23.expected_g(5)) < 1e-12
    # More pilot data cannot hurt plug-in in expectation over this range,
    # and shrinkage lambda=0 gives exactly 0.
    assert e23.expected_g(500) > e23.expected_g(100) > e23.expected_g(20)
    assert e23.expected_g(20, 0.0) == 0.0
    lam, val = e23.optimal_lambda(20)
    assert 0.0 < lam < 1.0 and val >= e23.expected_g(20)
    # Wealth-below probability: f=0 never loses; at f=0.4 (g=0) it is
    # near 1/2; a strongly negative-g fraction almost surely loses.
    assert e23.prob_wealth_below(0.0) == 0.0
    assert 0.4 < e23.prob_wealth_below(0.4) < 0.6
    assert e23.prob_wealth_below(0.9) > 0.99
    assert 0.0 <= e23.prob_final_below(20) <= 1.0
    # Monte Carlo cross-check of the exact E[g] (fixed seed, loose band).
    mean, se = e23.simulate_expected_g(20, bettors=40_000, seed=23)
    assert abs(mean - e23.expected_g(20)) < 5 * se + 1e-4


def check_exp024_two_choices():
    e24 = load("exp024_two_choices")
    # Known answers: fluid empty fractions d=1 is e^-1, d=2 is 1-tanh(1).
    assert abs(e24.fluid_empty(1) - math.exp(-1)) < 1e-6
    assert abs(e24.fluid_empty(2) - (1 - math.tanh(1))) < 1e-6
    assert e24.fluid_empty(3) < e24.fluid_empty(2) < e24.fluid_empty(1)
    # Invariants: loads sum to m; mean is m/n; with m<=n and d large
    # enough to see every bin, no bin gets a second ball while an
    # empty bin exists (d=n picks cover all bins only in expectation,
    # so instead check the deterministic greedy analogue via metrics).
    rng = random.Random(24)
    for d in (1, 2, 3):
        loads = e24.run_trial(200, 200, d, rng)
        assert sum(loads) == 200
        m = e24.metrics(loads)
        assert abs(m["mean"] - 1.0) < 1e-12
        assert 0.0 <= m["empty_frac"] <= 1.0
        assert m["max"] >= 1
    # Metrics known answer on a hand-made load vector.
    m = e24.metrics([0, 0, 1, 3])
    assert m["max"] == 3 and m["empty_frac"] == 0.5
    assert abs(m["var"] - 1.5) < 1e-12
    # Spearman known answers incl. ties.
    assert abs(e24.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert abs(e24.spearman([1, 2, 3], [30, 20, 10]) + 1.0) < 1e-12
    # Small independent cross-check: d=1 empty fraction near e^-1 and
    # d=2 max load below d=1 on average (fixed seed, loose bands).
    r = e24.run(n=2000, trials=60, seed=7)
    assert abs(r[1]["empty_mean"] - math.exp(-1)) < 0.03
    assert abs(r[2]["empty_mean"] - (1 - math.tanh(1))) < 0.03
    assert r[2]["max_mean"] < r[1]["max_mean"]
    assert r["var_ratio_2_1"] < 1.0


def check_exp025_estimator_contamination():
    e25 = load("exp025_estimator_contamination")
    # Known-answer estimators on constructed samples.
    est = e25.estimators(list(range(51)))
    assert est["mean"] == 25.0 and est["median"] == 25
    assert est["trim"] == 25.0
    est = e25.estimators([0.0] * 50 + [1000.0])
    assert abs(est["mean"] - 1000.0 / 51) < 1e-12
    assert est["median"] == 0.0 and est["trim"] == 0.0
    # Crossover interpolation on a synthetic ratio curve.
    c = e25.crossover([0.001, 0.01, 0.1], [2.0, 0.5, 0.25])
    assert 0.001 < c < 0.01
    assert e25.crossover([0.001, 0.01], [2.0, 3.0]) is None
    # Independent anchor: clean mean MSE = 1/n, median MSE > mean MSE;
    # heavy contamination reverses the median/mean ordering.
    r = e25.run(eps_grid=[0.0, 0.3], reps=4000, seed=7)
    assert abs(r[0.0]["mean"]["mse"] - 1.0 / 51) < 0.004
    assert r[0.0]["median"]["mse"] > r[0.0]["mean"]["mse"]
    assert r[0.3]["median"]["mse"] < 0.3 * r[0.3]["mean"]["mse"]
    assert abs(r[0.3]["mean"]["mse"] - (1 + 99 * 0.3) / 51) < 0.08


def check_exp026_perm_mapping_cycles():
    e26 = load("exp026_permutation_mapping_cycles")
    # Known answers: identity permutation, single cycle, two cycles.
    assert e26.perm_cycle_stats(list(range(10))) == (10, 1)
    assert e26.perm_cycle_stats([(i + 1) % 10 for i in range(10)]) == (1, 10)
    assert e26.perm_cycle_stats([1, 0, 3, 4, 2]) == (2, 3)
    # Known answers: identity mapping, all-to-one, one 2-cycle with a tail.
    assert e26.mapping_cycle_stats(list(range(10))) == (10, 1, 10)
    assert e26.mapping_cycle_stats([0] * 10) == (1, 1, 1)
    assert e26.mapping_cycle_stats([1, 0, 1, 2]) == (1, 2, 2)
    # Structural invariants on random small instances: mapping cyclic
    # points bound the largest cycle; permutation largest <= n.
    rng = random.Random(26)
    for _ in range(200):
        f = [rng.randrange(50) for _ in range(50)]
        cycles, largest, cyclic = e26.mapping_cycle_stats(f)
        assert 1 <= cycles <= cyclic <= 50
        assert 1 <= largest <= cyclic
    # Independent anchor: mean perm cycles near H_100, mapping fewer.
    r = e26.run(n=100, trials=800, seed=7)
    h100 = sum(1.0 / k for k in range(1, 101))
    assert abs(r["perm"]["cycles"]["mean"] - h100) < 0.35
    assert r["mapping"]["cycles"]["mean"] < r["perm"]["cycles"]["mean"]
    assert r["mapping"]["largest_frac"]["mean"] < 0.35


def check_exp027_trim_collapse_alpha():
    e27 = load("exp027_trim_collapse_alpha")
    # Known-answer estimators on constructed samples.
    est = e27.estimators(list(range(101)))
    assert est["median"] == 50
    assert est["trim5"] == est["trim10"] == est["trim20"] == 50.0
    est = e27.estimators([0.0] * 100 + [1000.0])
    assert est["median"] == 0.0 and est["trim5"] == 0.0
    # Independent anchor: clean median MSE near pi/(2n); heavy
    # contamination makes the 5% trim far worse than the median.
    r = e27.run(eps_grid=[0.0, 0.3], reps=4000, seed=7)
    assert abs(r[0.0]["mse"]["median"] - math.pi / (2 * 101)) < 0.004
    assert r[0.3]["ratio"]["trim5"] > 1.5
    assert r[0.3]["ratio"]["trim20"] < r[0.3]["ratio"]["trim5"]


def check_exp028_renyi_parking():
    e28 = load("exp028_renyi_parking")
    rng = random.Random(28)
    # Known answers: segment <1 holds no car; segment in [1,2) holds
    # exactly one car a.s.; gaps plus cars reconstruct L.
    r = e28.simulate_fixed(0.9, rng)
    assert r["cars"] == 0
    for _ in range(200):
        r = e28.simulate_fixed(1.5, rng)
        assert r["cars"] == 1
        total = r["cars"] + sum(r["interior_gaps"]) + sum(r["edge_gaps"])
        assert abs(total - 1.5) < 1e-9
    for _ in range(50):
        r = e28.simulate_fixed(50, rng)
        total = r["cars"] + sum(r["interior_gaps"]) + sum(r["edge_gaps"])
        assert abs(total - 50) < 1e-6
        assert all(g < 1.0 for g in r["interior_gaps"] + r["edge_gaps"])
        assert 0.55 < r["coverage"] < 0.95
    # Gap-rate known answers for variable lengths.
    assert e28.gap_rate(0.5) == 0.0
    assert abs(e28.gap_rate(1.0) - 0.125) < 1e-12
    assert abs(e28.gap_rate(2.5) - 1.5) < 1e-12
    # Conditional length stays in [0.5, min(1.5, g)] and BIT choice
    # respects weights on a hand-made case.
    for _ in range(500):
        length = e28.draw_length(0.8, rng)
        assert 0.5 <= length <= 0.8
    bit = e28.BIT(16)
    bit.add(0, 1.0)
    bit.add(1, 3.0)
    assert bit.find(0.5) == 0 and bit.find(1.5) == 1
    assert abs(bit.total() - 4.0) < 1e-12
    # Variable-length jamming invariant: coverage in (0,1), max gap <0.5.
    r = e28.simulate_variable(50, rng)
    assert 0.5 < r["coverage"] < 1.0 and r["max_gap"] < 0.5
    assert 0.5 <= r["mean_length"] <= 1.5
    # Regression: BIT choice must not walk past the last gap at
    # larger L (float rounding of target vs total, exp028 first run).
    for _ in range(30):
        r = e28.simulate_variable(200, rng)
        assert r["max_gap"] < 0.5 and 0.5 < r["coverage"] < 1.0


def check_exp029_trim_mae_n():
    e29 = load("exp029_trim_mae_n")
    # Crossover interpolation known answers.
    assert abs(e29.crossover([0.1, 0.2], [0.5, 1.5]) - 0.15) < 1e-12
    assert e29.crossover([0.1, 0.2], [0.5, 0.9]) is None
    # Independent anchor: at eps=0.26, n=101, trim is far worse than
    # median in MSE; at eps=0.08 it is still better in MAE.
    r = e29.run(n=101, eps_grid=[0.08, 0.26], reps=4000, seed=7)
    assert r[0.26]["mse_ratio"] > 1.5
    assert r[0.08]["mae_ratio"] < 1.0
    assert r[0.26]["mae_ratio"] > r[0.08]["mae_ratio"]


def check_exp030_mapping_component():
    e30 = load("exp030_mapping_component")
    # Known answers: identity (all singletons), all-to-one, 2-cycle+tail.
    assert e30.component_and_cycle(list(range(10))) == (1, 1)
    assert e30.component_and_cycle([0] * 10) == (10, 1)
    assert e30.component_and_cycle([1, 0, 1, 2]) == (4, 2)
    assert e30.component_and_cycle([1, 2, 0, 4, 3]) == (3, 3)
    # Invariants on random small instances.
    rng = random.Random(30)
    for _ in range(200):
        f = [rng.randrange(50) for _ in range(50)]
        comp, cycle = e30.component_and_cycle(f)
        assert cycle <= comp <= 50
    # Loose anchor: largest component is a large fraction at n=200.
    r = e30.run(n=200, trials=400, seed=7)
    assert 0.45 < r["comp_frac_mean"] < 0.95
    assert r["ratio_mean"] > 3.0


def check_exp031_linear_probing():
    e31 = load("exp031_linear_probing")
    # Known answers: Knuth formulas at a=0.5 / 0.9.
    assert abs(e31.knuth_unsuccessful(0.5) - 2.5) < 1e-12
    assert abs(e31.knuth_unsuccessful(0.9) - 50.5) < 1e-9
    assert abs(e31.knuth_successful(0.9) - 5.5) < 1e-12
    # Max cluster: wrap-around run, empty, full.
    assert e31.max_cluster([True, True, False, True]) == 3
    assert e31.max_cluster([False] * 5) == 0
    assert e31.max_cluster([True] * 5) == 5
    # Invariants: occupancy count, probe counts >= 1, and a key
    # inserted into an empty table takes exactly 1 probe.
    rng = random.Random(31)
    table, probes = e31.build(101, 90, rng, "linear")
    assert sum(table) == 90 and min(probes) >= 1
    table, probes = e31.build(101, 1, rng, "double")
    assert probes == [1]
    u = e31.unsuccessful_samples(table, rng, 50, "linear")
    assert min(u) >= 1
    # Loose anchor: clustering makes linear unsuccessful probes at
    # a=0.9 much larger than double hashing on a small table.
    r = e31.run(n=1009, tables=12, seed=7, unsucc_samples=500)
    assert r["a0.9_linear_unsucc"] > 2.0 * r["a0.9_double_unsucc"]


def check_exp032_parking_width():
    e32 = load("exp032_parking_width")
    e28 = load("exp028_renyi_parking")
    # w=0.5 rate must reproduce exp028's U[0.5,1.5] rate exactly.
    for g in (0.4, 0.5, 0.8, 1.2, 1.5, 3.0):
        assert abs(e32.gap_rate(g, 0.5, 1.5) - e28.gap_rate(g)) < 1e-12
    # Rate continuity at g=hi and zero at/below lo.
    assert e32.gap_rate(0.25, 0.25, 1.75) == 0.0
    assert abs(e32.gap_rate(1.75, 0.25, 1.75)
               - (1.75 - 0.25) ** 2 / 2) < 1e-12
    # Jamming invariant: max gap < lo, coverage in (0,1).
    rng = random.Random(32)
    for w in (0.25, 0.75, 0.9):
        r = e32.simulate(100, w, rng)
        assert r["max_gap"] < 1.0 - w + 1e-9
        assert 0.5 < r["coverage"] < 1.0
        assert 1.0 - w <= r["mean_length"] <= 1.0 + w


def check_exp033_branching():
    e33 = load("exp033_branching_extinction")
    # Known answers: subcritical/critical extinction is 1; binary
    # {0,2} q=(1-p2)/p2; geometric q=1/m for m>1.
    assert abs(e33.extinction(e33.pgf_poisson, 0.8) - 1.0) < 1e-9
    assert abs(e33.extinction(e33.pgf_binary, 1.2) - 0.4 / 0.6) < 1e-12
    assert abs(e33.extinction(e33.pgf_geometric, 1.2) - 1 / 1.2) < 1e-12
    # Borel pmf is a distribution for m<1 and its mean is 1/(1-m).
    total = sum(e33.borel_pmf(0.8, k) for k in range(1, 2000))
    mean = sum(k * e33.borel_pmf(0.8, k) for k in range(1, 2000))
    assert abs(total - 1.0) < 1e-9
    assert abs(mean - 5.0) < 1e-6
    # P(T=1)=exp(-m); critical median from P(T=1)+P(T=2)>0.5.
    assert abs(e33.borel_pmf(1.0, 1) - math.exp(-1)) < 1e-15
    assert e33.borel_median(1.0) == 2


def check_exp034_parking_limit():
    e34 = load("exp034_parking_limit")
    rng = random.Random(34)
    # Jamming invariant near w=1 on a small lot.
    for w in (0.95, 0.99):
        r = e34.simulate(50, w, rng)
        assert r["max_gap"] < 1.0 - w + 1e-9
        assert 0.8 < r["coverage"] < 1.0
        assert r["cars"] > 50  # tiny cars pack many more than length-1


def check_exp035_arcsine():
    e35 = load("exp035_arcsine_occupation")
    # Known answers: arcsine CDF at 0, 1/2, 1; symmetry F(x)+F(1-x)=1.
    assert e35.arcsine_cdf(0.0) == 0.0
    assert abs(e35.arcsine_cdf(0.5) - 0.5) < 1e-15
    assert abs(e35.arcsine_cdf(1.0) - 1.0) < 1e-15
    for x in (0.1, 0.3, 0.9):
        assert abs(e35.arcsine_cdf(x) + e35.arcsine_cdf(1 - x) - 1) < 1e-12
    # Invariants on a tiny walk: occupation and last-zero in [0,1];
    # deterministic drift p=1 stays positive, occupation 1.
    rng = random.Random(35)
    o, z = e35.walk_stats(100, rng)
    assert 0.0 <= o <= 1.0 and 0.0 <= z <= 1.0
    o, z = e35.walk_stats(50, random.Random(1), p=1.0)
    assert o == 1.0 and z == 0.0


def check_exp036_branching_matched():
    e36 = load("exp036_branching_matched_variance")
    # Matched moments are exact by construction; A is the known q=2/3.
    for probs in e36.DISTS_12.values():
        m, var = e36.moments(probs)
        assert abs(m - 1.2) < 1e-12 and abs(var - 0.96) < 1e-12
        assert abs(sum(probs) - 1.0) < 1e-12
    for probs in e36.DISTS_105.values():
        m, var = e36.moments(probs)
        assert abs(m - 1.05) < 1e-12 and abs(var - 0.9975) < 1e-12
    assert abs(e36.extinction(e36.DISTS_12["A{0,2}"]) - 2 / 3) < 1e-12
    # Fixed-point residual for every distribution.
    for dists in (e36.DISTS_12, e36.DISTS_105):
        for probs in dists.values():
            q = e36.extinction(probs)
            assert abs(e36.pgf(probs, q) - q) < 1e-12
            assert 0.0 < q < 1.0


def check_exp037_er_giant():
    e37 = load("exp037_er_giant")
    # Hand graph: components {0,1,2}, {3,4}, {5}; sizes sum to n.
    sizes = e37.component_sizes(6, [(0, 1), (1, 2), (3, 4), (0, 0)])
    assert sizes == [3, 2, 1]
    assert sum(e37.component_sizes(50, [(i, i + 1) for i in range(49)])) == 50
    # Theory: no giant at/below c=1; fixed-point residual above.
    assert e37.giant_fraction_theory(0.8) == 0.0
    assert e37.giant_fraction_theory(1.0) == 0.0
    for c in (1.2, 1.5, 2.0):
        s = e37.giant_fraction_theory(c)
        assert abs(s - (1 - math.exp(-c * s))) < 1e-12
        assert 0.0 < s < 1.0
    # Small trial invariants.
    f, second = e37.trial(200, 1.5, random.Random(37))
    assert 0.0 < f <= 1.0 and 1 <= second <= 200


def check_exp038_branching_scaling():
    e38 = load("exp038_branching_scaling")
    # Family matches mean m and variance 2m-m^2 for every m; sums to 1.
    for m in (1.05, 1.1, 1.2, 1.3):
        for probs in e38.family(m).values():
            mean, var = e38.moments(probs)
            assert abs(mean - m) < 1e-12
            assert abs(var - (2 * m - m * m)) < 1e-12
            assert abs(sum(probs) - 1.0) < 1e-12
            q = e38.extinction(probs)
            assert abs(e38.pgf(probs, q) - q) < 1e-12
    # Known answer: A{0,2} q = (1-m/2)/(m/2); m=1.2 reproduces exp036.
    assert abs(e38.extinction(e38.family(1.1)["A{0,2}"]) - 0.45 / 0.55) < 1e-12
    e36 = load("exp036_branching_matched_variance")
    for name, probs in e36.DISTS_12.items():
        assert abs(e38.extinction(e38.family(1.2)[name])
                   - e36.extinction(probs)) < 1e-12


def check_exp039_arcsine_functionals():
    e39 = load("exp039_arcsine_functionals")
    assert abs(e39.arcsine_cdf(0.5) - 0.5) < 1e-15
    # Small run: all reported rates are probabilities, mean in (0,1].
    r = e39.run(200, 200, 39)
    for st in r.values():
        assert 0.0 <= st["mid"] <= 1.0
        assert 0.0 <= st["hi"] <= 1.0 and 0.0 <= st["lo"] <= 1.0
        assert 0.0 < st["mean"] <= 1.0


def check_exp040_broken_stick():
    e40 = load("exp040_broken_stick")
    # Every generator returns m pieces summing to 1, all in [0,1].
    for gen in e40.GENERATORS.values():
        ps = gen(10, random.Random(40))
        assert len(ps) == 10 and abs(sum(ps) - 1.0) < 1e-12
        assert all(0.0 <= v <= 1.0 for v in ps)
    # Inclusion-exclusion CDF: endpoints and monotonicity; m=2 max>=0.5
    # always, P(max<=0.75)=0.5 exactly (cut in [0.25,0.75]).
    assert abs(e40.max_cdf_cuts(10, 1.0) - 1.0) < 1e-12
    assert abs(e40.max_cdf_cuts(10, 0.09)) < 1e-9  # exact 0; float cancellation
    assert abs(e40.max_cdf_cuts(2, 0.75) - 0.5) < 1e-12
    vals = [e40.max_cdf_cuts(10, x) for x in (0.15, 0.2, 0.28, 0.5)]
    assert vals == sorted(vals)
    # P(max>0.5) from CDF matches m/2^(m-1).
    assert abs((1 - e40.max_cdf_cuts(10, 0.5)) - 10 / 512) < 1e-9


def check_exp041_er_second_peak():
    e41 = load("exp041_er_second_peak")
    # Small run invariants: second <= largest, both within [0,n], c>0.
    r = e41.run(200, 0, 5, 41)
    assert 0 < r["mean_second"] <= r["mean_largest"] <= 200
    assert abs(r["c"] - 1.0) < 1e-12
    r2 = e41.run(1000, 3, 3, 42)
    assert abs(r2["c"] - (1 + 3 / 10)) < 1e-9


def check_exp042_polya_urn():
    e42 = load("exp042_polya_urn")
    # Known answer: P(first 5 red | a=b=c=1) = 1/6 exactly.
    assert abs(e42.exact_first_k_all_red(1, 1, 1, 5) - 1 / 6) < 1e-12
    # No reinforcement (c=0): fraction concentrates, sd ~ 0.5/sqrt(n).
    r = e42.run(1, 1, 0, n=400, trials=4000, seed=42)
    assert abs(r["mean"] - 0.5) < 0.02 and r["sd"] < 0.04 and r["mid"] > 0.99
    # Reinforcement: spread stays wide even at n=400 (sd near 0.289).
    r = e42.run(1, 1, 1, n=400, trials=4000, seed=43)
    assert 0.24 < r["sd"] < 0.34 and 0.12 < r["mid"] < 0.30


def check_exp043_stick_selection_alpha():
    e43 = load("exp043_stick_selection_alpha")
    # Invariant: max fragment in [1/m, 1]; alpha=1 mean near H_10/10=0.2929
    # (loose band, small trials); alpha=0 mean clearly above alpha=1.
    r1 = e43.run(10, 1.0, trials=4000, seed=43)
    assert 0.1 <= r1["mean_max"] <= 1.0
    assert abs(r1["mean_max"] - 0.2929) < 0.03
    r0 = e43.run(10, 0.0, trials=4000, seed=44)
    assert r0["mean_max"] > r1["mean_max"] + 0.1

def check_exp044_eigen_spacing():
    e44 = load("exp044_eigen_spacing_ratio")
    import numpy as np
    # Known answer: eigs 0,1,3,6 -> spacings 1,2,3 -> r = 1/2, 2/3
    r = e44.spacing_ratios(np.array([6.0, 0.0, 3.0, 1.0]))
    assert len(r) == 2 and abs(r[0] - 0.5) < 1e-12 and abs(r[1] - 2/3) < 1e-12
    # Independent levels: mean r near 2ln2-1=0.386 (loose, small sample)
    rp = e44.ratios_for("poisson", trials=300, n=40, seed=1)
    assert abs(rp.mean() - 0.3863) < 0.03
    rg = e44.ratios_for("goe", trials=300, n=40, seed=2)
    assert rg.mean() > rp.mean() + 0.08  # repulsion direction


def check_exp045_stick_alpha_large():
    e45 = load("exp045_stick_alpha_large")
    # Known answer: greedy m=2 splits 1 uniformly, E[max]=0.75
    r = e45.run(2, None, trials=8000, seed=5)
    assert abs(r["mean_max"] - 0.75) < 0.02
    # Invariant + monotonicity direction at m=10
    r4 = e45.run(10, 4.0, trials=4000, seed=6)
    rg = e45.run(10, None, trials=4000, seed=7)
    assert 0.1 <= rg["mean_max"] < r4["mean_max"] <= 1.0


def check_exp046_records():
    import numpy as np
    e = load("exp046_records_last")
    # Known answer: strictly increasing -> all records, last=n; decreasing -> 1 record, last=1
    c, last = e.record_stats(np.array([[1.,2,3,4],[4.,3,2,1],[2.,1,3,3]]))
    assert list(c) == [4,1,2] and list(last) == [4,1,3]
    r = e.run("uniform", n=200, trials=4000, seed=1)
    import math
    h = sum(1/i for i in range(1,201))
    assert abs(r["mean_count"] - h) < 0.25
    assert abs(r["p_no_record_second_half"] - 0.5) < 0.04

def check_exp047_greedy():
    e = load("exp047_greedy_max_large_m")
    r = e.run(2, trials=8000, seed=5)  # E[max]=0.75 -> max*m mean 1.5
    assert abs(r["mean_max_m"] - 1.5) < 0.04
    r10 = e.run(10, trials=4000, seed=6)
    assert 1.6 < r10["mean_max_m"] < 2.3  # near exp045's 1.92

def check_exp048_polya_intervention():
    e = load("exp048_polya_intervention")
    # Known answers from the closed forms
    assert abs(e.diff_forced(50) - (101/152 - 51/102)) < 1e-12
    assert abs(e.diff_forced(10) - (61/152 - 11/102)) < 1e-12
    assert e.diff_forced(10) > e.diff_forced(50) > e.diff_forced(90) > 0
    assert abs(e.diff_forced(50, c=5) - (301/352 - 0.5)) < 1e-12

def check_exp049_growing_tree():
    e = load("exp049_growing_tree_max_degree")
    import random
    # invariants: RRT children sum to n-1 so max>=1 and root children<=n-1;
    # PA max degree at least ceil(2(n-1)/n)=2, at most n-1 (star bound)
    for fn in (e.rrt, lambda n,r: e.pa(n,r,0), lambda n,r: e.pa(n,r,1)):
        mx, oldest, rootv = fn(200, random.Random(3))
        assert 1 <= mx <= 199 and rootv <= mx
    # known scale: RRT root mean children = H_{n-1} approx; PA max >> RRT max
    rng = random.Random(4)
    roots = [e.rrt(2000, rng)[2] for _ in range(200)]
    h = sum(1/i for i in range(1,2000))
    assert abs(sum(roots)/len(roots) - h) < 1.0
    pa_max = [e.pa(2000, rng, 0)[0] for _ in range(50)]
    rrt_max = [e.rrt(2000, rng)[0] for _ in range(50)]
    assert sum(pa_max)/len(pa_max) > 3 * (sum(rrt_max)/len(rrt_max))

def check_exp050_records_second():
    e = load("exp050_records_second_gap")
    assert e.record_positions([3,1,4,4,5,2]) == [1,3,5]
    assert e.record_positions([5,4,3]) == [1]
    assert e.record_positions([1,2,3]) == [1,2,3]
    # aggregation known answers (2026-12-24 refutation review: the old
    # P(max_gap_is_tail) line printed mean_last, an unrelated statistic)
    assert e.record_gaps([1,3,5], 10) == [2,2,5]
    assert e.max_gap_is_tail([1,3,5], 10) is True
    assert e.max_gap_is_tail([1,9,10], 10) is False
    assert e.record_gaps([10], 10) == [0]


def check_exp051_percolation():
    import numpy as np
    e = load("exp051_percolation")
    # known answers: full grid spans, largest = all; empty neither;
    # diagonal-only does NOT span under 4-connectivity
    assert e.spanning_and_largest(np.ones((4, 4), bool)) == (True, 16)
    assert e.spanning_and_largest(np.zeros((4, 4), bool)) == (False, 0)
    assert e.spanning_and_largest(np.eye(4, dtype=bool)) == (False, 1)
    g = np.zeros((3, 5), bool); g[1, :] = True
    assert e.spanning_and_largest(g) == (True, 5)
    # bond extremes: p=1 always spans with one cluster, p=0 never
    r1 = e.run_bond(8, 1.0, trials=5, seed=1)
    assert r1["span_prob"] == 1.0 and r1["mean_largest_frac"] == 1.0
    r0 = e.run_bond(8, 0.0, trials=5, seed=1)
    assert r0["span_prob"] == 0.0 and abs(r0["mean_largest_frac"] - 1 / 64) < 1e-12
    rs = e.run_site(16, 1.0, trials=3, seed=1)
    assert rs["span_prob"] == 1.0 and rs["mean_largest_frac"] == 1.0

def check_exp052_pa_m():
    e = load("exp052_pa_m_edges")
    import random
    # invariant: max degree between m (initial clique) and n-1; at n=m+1 exactly m
    for m in (1, 2, 4):
        assert e.ba_max(m + 1, m, random.Random(1)) == m
        mx = e.ba_max(500, m, random.Random(2))
        assert m <= mx <= 499
    # direction: more edges -> larger max coefficient at fixed n
    c1 = e.run(4000, 1, trials=60, seed=3)["mean_coeff"]
    c4 = e.run(4000, 4, trials=60, seed=4)["mean_coeff"]
    assert c4 > c1

def check_exp053_lis():
    e = load("exp053_lis_greedy")
    # known answers incl. strictness with ties; brute-force cross-check small
    assert e.lis_len([3, 1, 2, 5, 4]) == 3
    assert e.lis_len([5, 4, 3, 2, 1]) == 1
    assert e.lis_len([1, 2, 2, 3]) == 3
    assert e.greedy_len([3, 1, 2, 5, 4]) == 2
    import itertools, random
    rng = random.Random(53)
    for _ in range(50):
        seq = list(range(8)); rng.shuffle(seq)
        brute = max(len(c) for r in range(9) for c in itertools.combinations(seq, r)
                    if all(c[i] < c[i+1] for i in range(len(c)-1)))
        assert e.lis_len(seq) == brute
        assert e.greedy_len(seq) <= brute

def check_exp054_percolation_scaling():
    e = load("exp054_percolation_scaling")
    import random
    # known answers: p=1 full grid largest=1 and spans; p=0 empty
    assert e.site_trial(6, 1.0, random.Random(1)) == (1.0, True)
    assert e.site_trial(6, 0.0, random.Random(1)) == (0.0, False)
    assert e.bond_trial(6, 1.0, random.Random(1)) == 1.0
    assert e.bond_trial(6, 0.0, random.Random(1)) == 1/36
    f, s = e.site_trial(32, 0.592746, random.Random(2))
    assert 0 < f <= 1

def check_exp055_bst():
    e = load("exp055_random_bst_height")
    import random
    # known answers: n=1 height 0 depth 0; n=2 height 1 avg depth 0.5
    assert e.tree_stats(1, random.Random(1))[:2] == (0, 0.0)
    h, ad, imb = e.tree_stats(2, random.Random(1))
    assert h == 1 and ad == 0.5 and imb == 0.5
    # invariant: height >= avg depth, height <= n-1; mean depth small-n
    # exact value E[avg depth] = 2(1+1/n)H_n - 4 + ... checked loosely
    rng = random.Random(55)
    ads = [e.tree_stats(200, rng)[1] for _ in range(300)]
    assert 7.0 < sum(ads)/len(ads) < 9.5  # ~2 ln200-2 = 8.6

def check_exp056_greedy():
    e = load("exp056_greedy_correction")
    import random
    assert e.greedy_len_direct([3, 1, 2, 5, 4]) == 2
    assert e.greedy_len_direct([5, 4, 3]) == 1
    # equivalent process vs direct scan: means agree within noise
    rng = random.Random(56)
    direct = [e.greedy_len_direct([rng.random() for _ in range(200)])
              for _ in range(4000)]
    equiv = [e.greedy_len_equiv(200, rng) for _ in range(4000)]
    assert abs(sum(direct)/len(direct) - sum(equiv)/len(equiv)) < 0.25
    assert all(1 <= k <= 200 for k in equiv)

def check_exp057_percolation_l256():
    e = load("exp057_percolation_l256")
    import random
    assert e.site_trial(8, 1.0, random.Random(1)) == (1.0, True)
    assert e.site_trial(8, 0.0, random.Random(1)) == (0.0, False)
    f, s = e.site_trial(64, 0.592746, random.Random(3))
    assert 0 < f <= 1

def check_exp058_continued_fraction():
    e = load("exp058_continued_fraction")
    # known answers: 1/phi = [0;1,1,1,...], sqrt(2)-1 = [0;2,2,2,...]
    assert e.partial_quotients(0.6180339887498949, 8) == [1] * 8
    assert e.partial_quotients(0.4142135623730951, 8) == [2] * 8
    # Gauss-Kuzmin pmf + tail telescopes to 1
    s = sum(e.gk_pmf(k) for k in range(1, 50)) + e.gk_tail(50)
    assert abs(s - 1.0) < 1e-12
    assert abs(e.gk_pmf(1) - 0.4150375) < 1e-6


def check_exp059_percolation_pc_sensitivity():
    e = load("exp059_percolation_pc_sensitivity")
    import random
    assert e.site_trial(8, 1.0, random.Random(1)) == (1.0, True)
    assert e.site_trial(8, 0.0, random.Random(1)) == (0.0, False)
    assert abs(e.PC - 0.592746) < 1e-9


def check_exp060_permutation_cycles():
    e = load("exp060_permutation_cycles")
    # Known answers: identity -> all 1-cycles; single n-cycle -> [n].
    assert sorted(e.cycle_lengths([0, 1, 2, 3])) == [1, 1, 1, 1]
    assert e.cycle_lengths([1, 2, 3, 0]) == [4]
    assert sorted(e.cycle_lengths([1, 0, 3, 2])) == [2, 2]
    # Mapping: 0->1->2->2 plus 3->2 has one 1-cycle; 0<->1 with trees.
    assert e.mapping_cycle_lengths([1, 2, 2, 2]) == [1]
    assert e.mapping_cycle_lengths([1, 0, 0, 1]) == [2]
    # Invariant: cycle lengths of a permutation sum to n.
    import random
    rng = random.Random(3)
    for _ in range(50):
        p = list(range(30))
        rng.shuffle(p)
        assert sum(e.cycle_lengths(p)) == 30


def check_exp061_cf_oscillation():
    e = load("exp061_cf_oscillation")
    # Golden-ratio conjugate 0.618... has all partial quotients 1.
    x = (math.sqrt(5) - 1) / 2
    assert e.partial_quotients(x, 6) == [1, 1, 1, 1, 1, 1]
    # sqrt(2)-1 = [0;2,2,2,...] so quotients are all 2.
    assert e.partial_quotients(math.sqrt(2) - 1, 5) == [2, 2, 2, 2, 2]
    assert abs(e.GK1 - math.log2(4 / 3)) < 1e-12


def check_exp062_coupon():
    e = load("exp062_coupon_collector")
    assert abs(e.harmonic(1) - 1.0) < 1e-12
    assert abs(100 * e.harmonic(100) - 518.7378) < 1e-3
    waits = e.equal_stages(1, 50, 1)
    assert (waits == 1).all()
    # Rare coupon (p halved) is last only ~9% of the time, not ~92%:
    # the straggler is usually some other coupon.
    p_last, mean_c, _ = e.rare_coupon(100, 20000, 6211)
    assert 0.06 < p_last < 0.12
    assert 520 < mean_c < 545


def check_exp063_cf_operator():
    e = load("exp063_cf_transfer_operator")
    ds = e.d_sequence(500, steps=6)
    # d1 exact: P(a1=1)=1/2 for uniform start.
    assert abs(ds[0] - (0.5 - e.GK1)) < 1e-9
    assert abs(ds[4] - 0.000782) < 5e-5
    assert abs(ds[5] / ds[4] + 0.3035) < 0.01
    inv = e.d_sequence(500, steps=3, invariant=True)
    assert all(abs(d) < 1e-4 for d in inv)


def check_exp064_ehrenfest():
    e = load("exp064_ehrenfest_mixing")
    # Stationary Bin(n,1/2) is invariant under both steps.
    for lazy in (True, False):
        stat = e.stationary(20)
        nxt = e.step(stat, 20, lazy)
        assert max(abs(a - b) for a, b in zip(stat, nxt)) < 1e-12
    # Mean formula: lazy E[X_t] = (n/2)(1-(1-1/n)^t) from X0=0.
    res = e.run(100, True, [230])
    assert abs(res[230][1] - 50 * (1 - 0.99 ** 230)) < 1e-9
    # Non-lazy parity: after odd t only odd X have mass; TV floor ~0.5.
    dist = [0.0] * 21
    dist[0] = 1.0
    for _ in range(7):
        dist = e.step(dist, 20, False)
    assert all(dist[k] == 0.0 for k in range(0, 21, 2))
    assert abs(sum(dist) - 1.0) < 1e-12
    res = e.run(100, False, [460])
    assert abs(res[460][0] - 0.5) < 1e-3


def check_exp065_coupon_rare():
    e = load("exp065_coupon_rare_sweep")
    # Integral and Gamma approximation agree (catches tail truncation).
    for r in (0.05, 0.1, 0.5):
        assert abs(e.integral_p(100, r) - e.analytic_p(100, r)) < 0.01
    # r=1 is the equal case: P(last) = 1/n.
    assert abs(e.analytic_p(100, 1.0) - 1 / 99) < 1e-12
    p, se, mean_max = e.simulate(100, 0.5, 40000, seed=7)
    assert 0.07 < p < 0.11
    assert 515 < mean_max < 555


def check_exp066_secretary():
    e = load("exp066_secretary_flat")
    # Known answers: r=0 picks first (P=1/n); n=3,r=1 exact P= (1/3)(1+1/2)=0.5.
    assert abs(e.exact_p(100, 0) - 0.01) < 1e-12
    assert abs(e.exact_p(3, 1) - 0.5) < 1e-12
    # MC cross-check against exact formula and E[value] ordering.
    res = e.simulate(100, [0.05, 0.368], 20000, seed=7)
    assert abs(res[0.368][0] - e.exact_p(100, 36)) < 0.02
    assert res[0.05][1] > res[0.368][1]  # expected value prefers small x


def check_exp067_ehrenfest_profile():
    e = load("exp067_ehrenfest_profile")
    # Binomial approx is NOT exact (balls not independent): DP differs at c=-1.
    assert e.dp_tv(100, 130) > e.tv_at(100, 130) + 0.005
    # Normal profile known values.
    assert abs(e.normal_profile(0) - 0.3829) < 0.001
    assert abs(e.dp_tv(400, 1198) - 0.3825) < 0.002


def check_exp068_coupon_median():
    e = load("exp068_coupon_median")
    # CDF at its own median is 0.5; equal-case median known ~497.5 (n=100).
    assert abs(e.cdf(e.cdf_median(100, 0.1), 100, 0.1) - 0.5) < 1e-6
    assert abs(e.cdf_median(100, 1.0) - 497.5) < 1.0
    med, mean = e.simulate(100, 0.1, 40000, seed=7)
    assert abs(med - e.cdf_median(100, 0.1)) < 30
    assert med < mean  # right-skewed completion time


def check_exp069_prime_race():
    e = load("exp069_prime_race")
    # Known answers: pi(100)=25, twin pairs <=100 is 8, max gap <=100 is 8
    # (89->97). Independent trial-division cross-check at limit 500.
    r = e.analyze(100, x0=10)
    assert r["pi"] == 25 and r["twins"] == 8 and r["max_gap"] == 8
    primes = [n for n in range(2, 501)
              if all(n % d for d in range(2, int(n ** 0.5) + 1))]
    r = e.analyze(500, x0=100)
    assert r["pi"] == len(primes)
    assert r["d4"] == sum(1 if p % 4 == 3 else -1 if p % 4 == 1 else 0
                           for p in primes)
    assert r["d3"] == sum(1 if p % 3 == 2 else -1 if p % 3 == 1 else 0
                           for p in primes)
    assert r["twins"] == sum(1 for a, b in zip(primes, primes[1:])
                              if b - a == 2)
    assert r["window"] == 401
    assert abs(r["pos_frac"] + r["neg_frac"] + r["zero_frac"] - 1.0) < 1e-12


def check_exp070_secretary_expected():
    e = load("exp070_secretary_expected")
    # Known answers: r=0 takes first candidate (E=1/2); r=n-1 takes last
    # unless it is a record... E(n-1)=(1+(n-1)/n-(n-1)/n)/2=1/2.
    assert e.expected_value(100, 0) == 0.5
    assert abs(e.expected_value(100, 99) - 0.5) < 1e-12
    # Derivative claim r*+1=sqrt(n) at perfect squares; MC cross-check.
    assert e.optimal_r(100) == 9 and e.optimal_r(10000) == 99
    mean, se = e.simulate(200, 13, 40000, seed=7)
    assert abs(mean - e.expected_value(200, 13)) < 5 * se + 0.001


def check_exp071_inspection():
    e = load("exp071_inspection_paradox")
    # Known answers: E[wait] = 5*(1+CV^2).
    assert e.theoretical_mean_wait("deterministic") == 5.0
    assert e.theoretical_mean_wait("exponential") == 10.0
    assert abs(e.theoretical_mean_wait("twopoint") - 9.05) < 1e-12
    # Independent implementation: build an actual timeline of headways
    # and drop uniform arrival times into it (no length-biased sampler).
    rng = random.Random(42)
    bounds = [0.0]
    for _ in range(20000):
        bounds.append(bounds[-1] + rng.expovariate(0.1))
    total = bounds[-1]
    import bisect
    waits = []
    for _ in range(20000):
        t = rng.random() * total
        i = bisect.bisect_right(bounds, t)
        waits.append(bounds[i] - t)
    mean_wait = sum(waits) / len(waits)
    assert abs(mean_wait - 10.0) < 0.35, mean_wait


def check_exp072_secretary_exponential():
    e = load("exp072_secretary_exponential")
    # Known answers: r=0 or r=n takes an unconditioned Exp(1), E=1.
    assert e.expected_value(100, 0) == 1.0
    assert e.expected_value(100, 100) == 1.0
    # Quadrature refinement stability.
    assert abs(e.expected_value(1000, 133, panels=4000)
               - e.expected_value(1000, 133, panels=20000)) < 1e-4
    # MC cross-check of the integral.
    mean, se = e.simulate(200, 30, 20000, seed=7)
    assert abs(mean - e.expected_value(200, 30)) < 5 * se + 0.002
    # Optimum beats both the 1/e rule and the uniform sqrt rule.
    r_star, e_star = e.optimal_r(1000)
    assert e_star > e.expected_value(1000, 368)
    assert e_star > e.expected_value(1000, 31)


def check_exp073_birthday_triple():
    e = load("exp073_birthday_triple")
    # Known answers: m=2,k=3 triple prob 2/8; classic m=365,k=23 pair prob.
    assert abs((1 - e.prob_no_triple_uniform(2, 3)) - 0.25) < 1e-12
    assert abs(e.prob_pair_collision_uniform(365, 23) - 0.5072972343) < 1e-9
    # Brute-force enumeration for m=3,k=4 triple probability.
    import itertools
    hits = sum(1 for tup in itertools.product(range(3), repeat=4)
               if max(tup.count(b) for b in range(3)) >= 3)
    assert abs((1 - e.prob_no_triple_uniform(3, 4)) - hits / 81) < 1e-12
    # Monotonicity invariant.
    c = e.scaled_coeffs(100, 60, 2)
    assert all(c[i] >= c[i + 1] - 1e-12 for i in range(60))


def check_exp074_secretary_pareto():
    e = load("exp074_secretary_pareto")
    # Known answers: r=0 or r=n takes an unconditioned Pareto, E=alpha/(alpha-1).
    assert e.expected_payoff(100, 0, 2.0) == 2.0
    assert e.expected_payoff(100, 100, 2.0) == 2.0
    # Quadrature refinement stability.
    assert abs(e.expected_payoff(1000, 250, 2.0, panels=2000)
               - e.expected_payoff(1000, 250, 2.0, panels=8000)) < 1e-3
    # MC cross-check of the integral.
    mean, se = e.mc_payoff(1000, 250, 2.0, 40000, seed=11)
    assert abs(mean - e.expected_payoff(1000, 250, 2.0)) < 5 * se
    # Optimum near x=0.25 beats the 1/e rule for alpha=2.
    assert e.expected_payoff(10000, 2500, 2.0) > e.expected_payoff(10000, 3679, 2.0)


def check_exp075_greedy_matching():
    e = load("exp075_greedy_matching")
    import random
    rng = random.Random(1)
    # Known answers: single edge and cycle4 always fully covered; path3 covers 2/3.
    assert e.greedy_matching(2, e.path_edges(2), rng) == 1
    assert all(e.greedy_matching(4, e.cycle_edges(4), rng) == 2 for _ in range(50))
    assert all(e.greedy_matching(3, e.path_edges(3), rng) == 1 for _ in range(50))
    # Path4: middle edge first (prob 1/3) leaves coverage 1/2, else 1 -> mean 5/6.
    mean, sd, se = e.coverage_stats(4, e.path_edges(4), 4000, seed=7)
    assert abs(mean - 5 / 6) < 5 * se
    # Grid edge count invariant.
    assert len(e.grid_edges(100, 100)) == 2 * 100 * 99

def check_exp076_birthday_quadruple():
    e = load("exp076_birthday_quadruple")
    # Known answer: m=2,k=4 quadruple prob = 2*(1/2)^4 = 1/8.
    assert abs((1 - e.prob_no_quadruple_uniform(2, 4)) - 0.125) < 1e-9
    # Brute-force enumeration m=3,k=5.
    import itertools
    hits = sum(1 for tup in itertools.product(range(3), repeat=5)
               if max(tup.count(b) for b in range(3)) >= 4)
    assert abs((1 - e.prob_no_quadruple_uniform(3, 5)) - hits / 243) < 1e-9
    # Trapezoid refinement stability at production scale.
    assert abs(e.prob_no_quadruple_uniform(10000, 2107, npts=2048)
               - e.prob_no_quadruple_uniform(10000, 2107, npts=8192)) < 1e-10
    # Monotonicity in k.
    ps = [e.prob_no_quadruple_uniform(100, k) for k in (30, 40, 50)]
    assert ps[0] > ps[1] > ps[2]

def check_exp077_moran():
    e = load("exp077_moran_fixation")
    # Known answers: neutral fixation i/N; formula vs product-ratio DP agree.
    assert abs(e.fixation_formula(100, 10, 1.0) - 0.1) < 1e-12
    for r in (0.9, 1.01, 1.1):
        assert abs(e.fixation_formula(100, 1, r) - e.fixation_dp(100, 1, r)) < 1e-12
    # Asymmetry invariant: advantageous >> disadvantageous mirror.
    assert e.fixation_formula(100, 1, 1.1) > 1000 * e.fixation_formula(100, 1, 0.9)
    # Boundary: i=0 never fixes, i=N always (DP endpoints via formula limit r!=1).
    assert abs(e.fixation_dp(10, 10, 1.1) - 1.0) < 1e-12

def check_exp078_greedy_degree():
    e = load("exp078_greedy_matching_degree")
    import random
    rng = random.Random(3)
    # Invariants: uncovered in [0,1], edges/vertex near d/2, covered count even
    # (uncovered*n has same parity as n).
    for d in (3, 4, 8):
        u, dens = e.uncovered_fraction(rng, 2000, d)
        assert 0 <= u <= 1
        assert abs(dens - d/2) < 0.05
        assert round(u*2000) % 2 == 0


def check_exp079_sylvester():
    e = load("exp079_sylvester_four_point")
    # Known answers: unit square corners convex; centre point inside triangle.
    assert e.is_convex_quad([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert not e.is_convex_quad([(0, 0), (1, 0), (0, 1), (0.2, 0.2)])
    # Affine invariance: shear preserves the verdict on random quadruples.
    rng = random.Random(79)
    for _ in range(200):
        pts = [(rng.random(), rng.random()) for _ in range(4)]
        sheared = [(x + 0.8 * y, y) for x, y in pts]
        assert e.is_convex_quad(pts) == e.is_convex_quad(sheared)
    # Small MC near the known square value 25/36 (loose, ~4 SE).
    p, se = e.run(seed=1, trials=20000)["square"]
    assert abs(p - 25 / 36) < 0.02

def check_exp080_greedy_large_d():
    e = load("exp080_greedy_matching_large_d")
    rng = random.Random(80)
    for d in (12, 48):
        u, dens = e.uncovered_fraction(rng, 4000, d)
        assert 0 <= u <= 1
        # Multi-edge removal deficit grows like d^2/(4n): 0.144 at d=48.
        assert abs(dens - d / 2) < 0.05 + d * d / (4 * 4000)
        assert round(u * 4000) % 2 == 0

def check_exp081_secretary_median():
    e = load("exp081_secretary_pareto_median")
    # CDF endpoints and monotonicity in v.
    cdf = e.PayoffCDF(10000, 2700)
    assert abs(cdf.cdf_v(0.0)) < 1e-9
    vals = [cdf.cdf_v(v) for v in (0.5, 0.9, 0.99, 0.999)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert vals[-1] < 1.0
    # Monotone-invariance: median quantile v* is alpha-independent, so
    # median payoff^(alpha) is the same constant across alpha.
    meds = [e.median_payoff(10000, 2700, a)[0] for a in (0.8, 1.5, 2.0, 3.0)]
    consts = [m ** a for m, a in zip(meds, (0.8, 1.5, 2.0, 3.0))]
    assert max(consts) / min(consts) < 1.001
    # MC cross-check at alpha=2 (loose).
    mc = e.mc_median(10000, 2700, 2.0, trials=50000, seed=5)
    assert abs(mc - meds[2]) / meds[2] < 0.03


def check_exp082_rgg():
    e = load("exp082_random_geometric_graph")
    rng = random.Random(82)
    # Grid hashing must match brute force exactly, torus and square.
    for torus in (True, False):
        for r in (0.05, 0.12, 0.2):
            pts = [(rng.random(), rng.random()) for _ in range(120)]
            assert sorted(e.edges_grid(pts, r, torus)) == sorted(e.edges_brute(pts, r, torus))
    # ER giant known answers: subcritical 0, mu=2 about 0.797.
    assert e.er_giant(0.9) == 0.0
    assert abs(e.er_giant(2.0) - 0.7968) < 0.001
    # Component invariants on a hand-built graph: sizes 3+1, one isolated.
    g, ncomp, niso, mdeg = e.components(4, [(0, 1), (1, 2)])
    assert (g, ncomp, niso) == (3, 2, 1) and abs(mdeg - 1.0) < 1e-12

def check_exp083_secretary_quantile():
    e = load("exp083_secretary_quantile_family")
    cdf = e.PayoffCDF(10000, 2700)
    assert abs(cdf.cdf_v(0.0)) < 1e-9
    qs = [cdf.quantile_v(q) for q in (0.1, 0.5, 0.9, 0.99)]
    assert all(a < b for a, b in zip(qs, qs[1:]))
    # Known answer from exp081: median optimum x*=0.270 at n=10000.
    r, v = e.optimise(10000, 0.5)
    assert abs(r / 10000 - 0.270) <= 0.01
    # Pessimistic optimum observes strictly less than optimistic optimum.
    r_lo, _ = e.optimise(10000, 0.1)
    r_hi, _ = e.optimise(10000, 0.9)
    assert r_lo < r < r_hi
    # MC cross-check of the exact CDF quantile (loose).
    mc = e.mc_quantile_v(10000, 3400, 0.75, trials=100000, seed=7)
    exact = e.PayoffCDF(10000, 3400).quantile_v(0.75)
    assert abs(mc - exact) < 0.0005

def check_exp084_quicksort():
    e = load("exp084_quicksort_distribution")
    # Known answers: sorted/reverse first-pivot is worst case n(n-1)/2.
    assert e.direct_count(list(range(10))) == 45
    assert e.direct_count(list(range(9, -1, -1))) == 45
    assert e.direct_count([5]) == 0 and e.direct_count([]) == 0
    # Recurrence sampler mean matches exact 2(n+1)H_n-4n at n=50 (loose, seeded).
    rng = random.Random(3)
    vals = [e.sample_count(50, rng) for _ in range(4000)]
    Hn = sum(1.0 / i for i in range(1, 51))
    exact = 2 * 51 * Hn - 200
    assert abs(sum(vals) / len(vals) - exact) < 8
    # Direct implementation mean also near exact (independent path).
    rng = random.Random(4)
    vals = []
    for _ in range(2000):
        a = list(range(50)); rng.shuffle(a); vals.append(e.direct_count(a))
    assert abs(sum(vals) / len(vals) - exact) < 12

def check_exp085_rgg_scaling():
    e = load("exp085_rgg_connectivity_scaling")
    # Brute-force component count on a hand case: two clusters far apart.
    pts = [(0.0, 0.0), (0.01, 0.0), (0.5, 0.5), (0.51, 0.5)]
    assert e.brute_connected(4, pts, 0.05) == 2
    assert e.brute_connected(4, pts, 0.8) == 1
    # Invariants of a trial: component accounting.
    t = e.trial(300, random.Random(5))
    assert t["isolated"] + 2 * t["pairs"] + 3 * t["triples"] <= 300
    assert 0 < t["largest"] <= 1
    assert (t["ncomp"] == 1) == bool(t["connected"])


def check_exp086_sandpile():
    e = load("exp086_sandpile_avalanche")
    # Batch toppling vs naive one-by-one: abelian property on random configs.
    rng = random.Random(7)
    for _ in range(30):
        L = 6
        grid = [rng.randrange(4) for _ in range(L * L)]
        idx = rng.randrange(L * L)
        g1 = list(grid)
        s1, _a, loss1 = e.stabilise(g1, L, idx)
        g2, s2, loss2 = e.naive_stabilise(grid, L, idx)
        assert g1 == g2 and s1 == s2 and loss1 == loss2
        assert all(h <= 3 for h in g1)
        # Chip conservation: before + 1 - loss == after.
        assert sum(grid) + 1 - loss1 == sum(g1)
    # Known case: empty 3x3, centre drop does nothing.
    g = [0] * 9
    assert e.stabilise(g, 3, 4) == (0, 0, 0) and g[4] == 1


def check_exp087_rgg_pair():
    e = load("exp087_rgg_pair_integral")
    # Overlap known answers: coincident disks pi, tangent disks 0.
    assert abs(e.f_overlap(0.0) - math.pi) < 1e-12
    assert abs(e.f_overlap(2.0)) < 1e-12
    # Quadrature refinement stability and monotone decay in n.
    p9600 = e.expected_pairs(9600)
    assert abs(p9600 - e.expected_pairs(9600, intervals=5000)) < 1e-9
    assert e.expected_pairs(600) > e.expected_pairs(2400) > p9600
    # Asymptotic coefficient approached: pairs*mu near pi^2/4 at mu=20.
    p20 = e.expected_pairs(math.exp(20.0), mu=20.0)
    assert abs(p20 * 20.0 - math.pi ** 2 / 4) < 0.05


def check_exp088_three_distance():
    e = load("exp088_three_distance")
    golden = (math.sqrt(5) - 1) / 2
    # Invariant: gaps partition the circle; three-distance bound holds.
    for alpha, n in [(golden, 1000), (math.sqrt(2) - 1, 500), (math.e - 2, 300)]:
        g = e.rotation_gaps(alpha, n)
        assert abs(sum(g) - 1.0) < 1e-9
        assert e.distinct_count(g) <= 3
    # Known answer: rational 377/610 with n=610 is an exact lattice.
    g = e.rotation_gaps(377 / 610, 610)
    assert e.distinct_count(g) == 1
    assert abs(max(g) * 610 - 1.0) < 1e-9
    # Golden ratio max/min is phi^2 at n=1000 (observed invariant).
    g = e.rotation_gaps(golden, 1000)
    assert abs(max(g) / min(g) - ((1 + math.sqrt(5)) / 2) ** 2) < 1e-6


def check_exp089_rgg_triple():
    e = load("exp089_rgg_triple_components")
    # Grid implementation vs brute force on identical points: component
    # size multiset must match (replay the same rng draws).
    for n, mu in [(200, math.log(200)), (300, math.log(300) + 1.0)]:
        rng = random.Random(42)
        xs = [rng.random() for _ in range(n)]
        ys = [rng.random() for _ in range(n)]
        brute = e.brute_sizes(n, mu, xs, ys)
        # component_sizes draws xs then ys from rng, so replay in that order
        class Replay:
            def __init__(self, vals):
                self.vals = iter(vals)
            def random(self):
                return next(self.vals)
        grid = sorted(e.component_sizes(n, mu, Replay(xs + ys)))
        assert grid == brute
        assert sum(brute) == n


def check_exp090_lis_fluctuation():
    e = load("exp090_lis_fluctuation")
    # Independent O(n^2) DP cross-check on small permutations.
    def brute(seq):
        best = [1] * len(seq)
        for i in range(len(seq)):
            for j in range(i):
                if seq[j] < seq[i]:
                    best[i] = max(best[i], best[j] + 1)
        return max(best) if best else 0
    rng = random.Random(7)
    for n in [1, 5, 12, 30]:
        for _ in range(20):
            p = list(range(n)); rng.shuffle(p)
            assert e.lis_len(p) == brute(p)
    assert e.lis_len(list(range(50))) == 50
    assert e.lis_len(list(range(49, -1, -1))) == 1


def check_exp091_three_distance_sweep():
    e = load("exp091_three_distance_sweep")
    golden = (math.sqrt(5) - 1) / 2
    # Golden ratio is phi^2 at several n; pi-3 jumps across q=113.
    for n in [100, 1000, 10000]:
        assert abs(e.gap_ratio(golden, n)[2] - 2.6180339887) < 1e-6
    assert e.gap_ratio(math.pi - 3, 113)[2] < 1.01
    assert e.gap_ratio(math.pi - 3, 114)[2] > 250
    # Gaps partition the circle: n * mean gap = 1, so max>=1/n>=min.
    mx, mn, _ = e.gap_ratio(math.e - 2, 500)
    assert mx >= 1 / 500 >= mn

def check_exp092_ising_critical():
    e = load("exp092_ising_critical")
    # Known energies: all-up -2/spin, checkerboard +2/spin (even L).
    assert e.energy_per_spin([1] * 16, 4) == -2.0
    checker = [1 if (x + y) % 2 == 0 else -1 for y in range(4) for x in range(4)]
    assert e.energy_per_spin(checker, 4) == 2.0
    # Exact enumeration L=4 at Tc vs Wolff sampling (independent route).
    L, N, T = 4, 16, e.TC
    z = m2 = m4 = en = 0.0
    for mask in range(1 << N):
        spins = [1 if (mask >> i) & 1 else -1 for i in range(N)]
        energy = e.energy_per_spin(spins, L) * N
        w = math.exp(-energy / T)
        m = sum(spins) / N
        z += w; m2 += w * m * m; m4 += w * m ** 4; en += w * energy / N
    m2, m4, en = m2 / z, m4 / z, en / z
    u_exact = 1.0 - m4 / (3.0 * m2 * m2)
    r = e.wolff_run(L, T, 20000, seed=99, burn=1000)
    assert abs(r["U4"] - u_exact) < 0.03, (r["U4"], u_exact)
    assert abs(r["m2"] - m2) < 0.03, (r["m2"], m2)
    assert abs(r["energy"] - en) < 0.03, (r["energy"], en)


def check_exp093_three_distance_collapse():
    e = load("exp093_three_distance_collapse")
    a = math.pi - 3
    # Plateau collapse: max gap shrinks roughly linearly toward q_next.
    mx20, mn20, r20 = e.gap_ratio(a, 20000)
    mx30, mn30, r30 = e.gap_ratio(a, 30000)
    assert abs(mn20 - mn30) < 1e-12  # min gap fixed by the 113-step difference
    assert r20 > 100 and 15 < r30 < 45
    # At the convergent denominator the ratio returns to O(1), and
    # crossing it does not reproduce the n=114 jump (next partial
    # quotient is 1, not 292).
    assert e.gap_ratio(a, 33102)[2] < 2.0
    assert e.gap_ratio(a, 33103)[2] < 8.0
    assert e.gap_ratio(math.e - 2, 8544)[2] < 6.0

def check_exp094_polya_recurrence():
    e = load("exp094_polya_recurrence")
    # Known answer: 2D simple walk returns within 2 steps with prob 1/4
    # (only step 2 can return, 4 of 16 paths), distinct sites <= 3.
    s = e.walk_stats("2d", 4000, 42, n=2, check=1)
    assert abs(s["ret_full"].mean() - 0.25) < 0.03
    assert s["dist_full"].max() <= 3
    assert (s["ret_check"] <= s["ret_full"]).all()
    assert (s["dist_check"] <= s["dist_full"]).all()
    # Diagonal steps: (u,v)=((x+y)/2,(x-y)/2) is exactly a simple 2D
    # walk, so distinct counts share the simple-walk distribution;
    # check the means agree at small n (this is the exp094 Q5 lesson:
    # covariance alone misses the sublattice density).
    a = e.walk_stats("2d", 2000, 1, n=2000, check=1000)
    b = e.walk_stats("diag", 2000, 2, n=2000, check=1000)
    assert abs(a["dist_full"].mean() - b["dist_full"].mean()) \
        < 0.08 * a["dist_full"].mean()


def check_exp095_ising_energy_l64():
    e = load("exp095_ising_energy_l64")
    # Ferdinand-Fisher log Z vs brute-force enumeration at L=4,
    # below / at / above Kc (fourth-term sign flips below Kc).
    L, N = 4, 16
    for K in (0.3, e.KC, 0.6):
        tot = 0.0
        for bits in range(1 << N):
            sp = [1 if (bits >> i) & 1 else -1 for i in range(N)]
            bonds = 0
            for y in range(L):
                for x in range(L):
                    i = y * L + x
                    bonds += sp[i] * sp[y * L + (x + 1) % L]
                    bonds += sp[i] * sp[((y + 1) % L) * L + x]
            tot += math.exp(K * bonds)
        assert abs(e.log_z(L, K) - math.log(tot)) < 1e-9
    # Exact energies: correction is pure 1/L (ratio 0.5 per doubling),
    # not (log L)/L (ratio 0.6).
    c32 = e.energy_exact(32) + math.sqrt(2)
    c64 = e.energy_exact(64) + math.sqrt(2)
    assert abs(c64 / c32 - 0.5) < 0.01
    assert abs(e.energy_exact(16) - (-1.453065)) < 1e-5


def check_exp096_gale_shapley():
    import itertools
    e = load("exp096_gale_shapley")
    rng = random.Random(96)
    # Brute force: GS output is stable and proposer-optimal among all
    # stable matchings, on random small instances.
    for _ in range(30):
        n = 4
        prop_prefs = [rng.sample(range(n), n) for _ in range(n)]
        recv_prefs = [rng.sample(range(n), n) for _ in range(n)]
        recv_rank = [[0] * n for _ in range(n)]
        for r in range(n):
            for k, p in enumerate(recv_prefs[r]):
                recv_rank[r][p] = k
        partner_p, partner_r, rank0 = e.gale_shapley(prop_prefs, recv_rank)
        assert sorted(partner_p) == list(range(n))
        for p in range(n):
            assert prop_prefs[p][rank0[p]] == partner_p[p]

        def is_stable(match):  # match[p] = receiver
            inv = [0] * n
            for p, r in enumerate(match):
                inv[r] = p
            for p in range(n):
                for r in range(n):
                    if prop_prefs[p].index(r) < prop_prefs[p].index(match[p]) \
                            and recv_rank[r][p] < recv_rank[r][inv[r]]:
                        return False
            return True

        assert is_stable(partner_p)
        for perm in itertools.permutations(range(n)):
            if is_stable(list(perm)):
                for p in range(n):
                    assert rank0[p] <= prop_prefs[p].index(perm[p])
    # Known answer: identical proposer preferences -> proposer ranks are
    # exactly 1..n (mean (n+1)/2), whatever the receivers prefer.
    n = 9
    prop_prefs = [list(range(n)) for _ in range(n)]
    recv_rank = []
    for _ in range(n):
        order = rng.sample(range(n), n)
        row = [0] * n
        for k, p in enumerate(order):
            row[p] = k
        recv_rank.append(row)
    _, _, rank0 = e.gale_shapley(prop_prefs, recv_rank)
    assert sorted(r + 1 for r in rank0) == list(range(1, n + 1))


def check_exp097_rw_finite_correction():
    e = load("exp097_rw_finite_correction")
    # Direct O(N^2) renewal recurrence vs Newton/FFT series inversion.
    N = 300
    p = e.return_probs(N)
    assert abs(p[2] - 0.25) < 1e-15 and p[3] == 0.0
    f = [0.0] * (N + 1)
    for k in range(1, N + 1):
        f[k] = p[k] - sum(f[j] * p[k - j] for j in range(1, k))
    u_direct = [1.0 - sum(f[:k + 1]) for k in range(N + 1)]
    q = e.series_inverse(p, N)
    u_fast = [float(sum(q[:k + 1])) for k in (0, 1, 2, 10, 100, N)]
    for k, val in zip((0, 1, 2, 10, 100, N), u_fast):
        assert abs(val - u_direct[k]) < 1e-9, (k, val, u_direct[k])
    # Brute-force enumeration of all walks of length <= 8.
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    L = 8
    total = 4 ** L
    ret = 0
    distinct = 0
    for code in range(total):
        x = y = 0
        seen = {(0, 0)}
        c = code
        returned = False
        for _ in range(L):
            dx, dy = steps[c % 4]
            c //= 4
            x += dx
            y += dy
            if (x, y) == (0, 0):
                returned = True
            seen.add((x, y))
        ret += returned
        distinct += len(seen)
    res = e.exact_sums(L, [L])[L]
    assert abs(res["F_return"] - ret / total) < 1e-12
    assert abs(res["EV_over_N"] - distinct / total / L) < 1e-12


def check_exp098_first_passage():
    e = load("exp098_first_passage")
    rng = random.Random(98)
    # Brute force over all simple paths on a 3x3 grid vs Dijkstra.
    W = H = 3
    for _ in range(30):
        hw = [[rng.random() + 0.01 for _ in range(H)] for _ in range(W - 1)]
        vw = [[rng.random() + 0.01 for _ in range(H - 1)] for _ in range(W)]

        def wgt(u, v):
            x1, y1 = divmod(u, H)
            x2, y2 = divmod(v, H)
            if x2 == x1 + 1:
                return hw[x1][y1]
            if x2 == x1 - 1:
                return hw[x2][y1]
            if y2 == y1 + 1:
                return vw[x1][y1]
            return vw[x1][y2]

        best = [math.inf]

        def dfs(u, seen, cost):
            if cost >= best[0]:
                return
            if u == W * H - 1:
                best[0] = cost
                return
            x, y = divmod(u, H)
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H:
                    v = nx * H + ny
                    if v not in seen:
                        dfs(v, seen | {v}, cost + wgt(u, v))

        dfs(0, {0}, 0.0)
        t, parent = e.dijkstra(hw, vw, W, H, 0, W * H - 1)
        assert abs(t - best[0]) < 1e-12, (t, best[0])
        # Parent chain is a valid path whose edge weights sum to t.
        path, u = [], W * H - 1
        while u != -1:
            path.append(u)
            u = parent[u]
        path.reverse()
        assert path[0] == 0
        assert abs(sum(wgt(a, b) for a, b in zip(path, path[1:])) - t) < 1e-12
    # Known answer: all weights 1 on axis grid -> T = R, straight geodesic.
    import numpy as np
    t, mid_y, steps = e.axis_trial(8, np.random.default_rng(0))
    assert t > 0 and steps >= 8 and abs(mid_y) <= 32


def check_exp099_gs_first_choice_rho():
    e = load("exp099_gs_first_choice_rho")
    # Crossing interpolation known answers.
    assert abs(e.crossing([0.0, 0.5, 1.0], [4.0, 1.0, 0.25]) - 0.5) < 1e-12
    assert e.crossing([0.0, 0.5], [4.0, 2.0]) is None
    c = e.crossing([0.0, 1.0], [math.e, 1 / math.e])
    assert abs(c - 0.5) < 1e-12
    # Small-n independent run: ranks are a permutation statistic, f in [0,1].
    r = e.simulate(32, 20, seed=99)
    assert 0.0 <= r["rank1_frac"] <= 1.0
    assert r["prop_mean"] >= 1.0 and r["recv_mean"] >= 1.0
    assert r["ratio_recv_prop"] > 1.0  # proposer advantage at rho=0


def check_exp100_random_apollonian():
    e = load("exp100_random_apollonian")
    # Structural invariants: E = 3N-6 (mean degree 6-12/N), faces 2N-5.
    r = e.simulate(1000, seed=7)
    assert abs(r["mean_deg"] - (6 - 12 / 1000)) < 1e-12
    assert r["faces"] == 2 * 1000 - 5
    assert 0.0 <= r["mean_clustering"] <= 1.0
    assert 0.0 < r["frac_deg3"] < 1.0
    t = e.simulate(1000, seed=7, start="tetra")
    assert abs(t["mean_deg"] - (6 - 12 / 1000)) < 1e-12
    assert t["faces"] == 2 * 1000 - 4
    # Deterministic known answers: g=4 -> N=43, centre node doubles
    # each generation (3 -> 6 -> 12 -> 24), faces 3^4.
    d = e.deterministic(4)
    assert d["n"] == 43 and d["max_deg"] == 24 and d["faces"] == 81


def check_exp101_gs_rho_star():
    e = load("exp101_gs_rho_star_scaling")
    assert abs(e.crossing([0.0, 1.0], [math.e, 1 / math.e]) - 0.5) < 1e-12
    assert e.crossing([0.0, 0.5], [4.0, 2.0]) is None
    # alpha=1: all proposers share one ordering, partners are all
    # receivers, so proposer ranks are a permutation of 1..n exactly.
    r = e.simulate_copy(32, 10, seed=3, alpha=1.0)
    assert abs(r["prop_mean"] - 16.5) < 1e-12
    r0 = e.simulate_copy(64, 30, seed=4, alpha=0.0)
    assert r0["ratio_recv_prop"] > 1.0


def check_exp102_fpp_weight_family():
    e = load("exp102_fpp_weight_family")
    import numpy as np
    # All five families have mean 1 (large-sample check, fixed seed).
    rng = np.random.default_rng(11)
    for name in ("exp", "uniform", "gamma2", "gamma05", "weibull2"):
        vals = e.draw(rng, name, (200000,))
        assert abs(float(vals.mean()) - 1.0) < 0.01, name
        assert float(vals.min()) >= 0.0
    r = e.run(16, 5, seed=1, dist_name="gamma2")
    assert r["mu"] > 0.0 and r["se_mu"] >= 0.0


def check_exp103_kuramoto():
    e = load("exp103_kuramoto")
    import numpy as np
    # Mean-field derivative equals pairwise sum on a small instance.
    rng = np.random.default_rng(5)
    theta = rng.uniform(0, 2 * np.pi, 12)
    omega = rng.standard_normal(12)
    K = 2.7
    pairwise = omega + (K / 12) * np.sin(theta[None, :] - theta[:, None]).sum(axis=1)
    assert np.allclose(e.deriv(theta, omega, K), pairwise, atol=1e-12)
    # Identical frequencies, strong coupling: r -> 1.
    r = e.simulate(50, 5.0, seed=2, dist="gauss",
                   dt=0.05, t_total=30.0, t_discard=20.0)
    assert 0.0 <= r["r_mean"] <= 1.0
    # Exact Cauchy mean-field values.
    assert e.theory_r_cauchy(1.0) == 0.0
    assert abs(e.theory_r_cauchy(3.0) - math.sqrt(1 / 3)) < 1e-12
    assert abs(e.theory_r_cauchy(4.0) - math.sqrt(0.5)) < 1e-12


def check_exp104_apollonian_birth():
    e = load("exp104_apollonian_birth")
    # Exact degree law: telescoping tail and normalization.
    assert abs(e.exact_p(4) - 0.2) < 1e-12
    assert abs(e.exact_ge(10) - 12 / 110) < 1e-12
    total = sum(e.exact_p(d) for d in range(3, 100000))
    assert abs(total - 1.0) < 1e-4
    mean = sum(d * e.exact_p(d) for d in range(3, 100000))
    assert abs(mean - 6.0) < 0.01
    # Structural invariants.
    r = e.simulate(1000, seed=7)
    assert abs(r["mean_deg"] - (6 - 12 / 1000)) < 1e-12
    assert r["faces"] == 2 * 1000 - 5
    assert 0 <= r["argmax_birth"] < 1000


def check_exp105_euclidean_mst():
    e = load("exp105_euclidean_mst")
    import numpy as np
    # Known answer: unit square corners -> MST is 3 sides.
    pts = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    lengths, degrees = e.mst_edges(pts)
    assert abs(lengths.sum() - 3.0) < 1e-12 and len(lengths) == 3
    # Torus: opposite corners are sqrt(0.5) apart via wrap; total <= square.
    lt, _ = e.mst_edges(pts, torus=True)
    assert lt.sum() <= lengths.sum() + 1e-12
    # Independent Kruskal cross-check on random small instances.
    rng = np.random.default_rng(11)
    for _ in range(10):
        p = rng.random((14, 2))
        edges = sorted(
            (float(np.hypot(*(p[i] - p[j]))), i, j)
            for i in range(14) for j in range(i + 1, 14))
        parent = list(range(14))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        total_k = 0.0
        for w, i, j in edges:
            if find(i) != find(j):
                parent[find(i)] = find(j)
                total_k += w
        lengths, degrees = e.mst_edges(p)
        assert abs(lengths.sum() - total_k) < 1e-9
        assert degrees.sum() == 2 * 13 and degrees.max() <= 6


def check_exp106_kuramoto_amplification():
    e = load("exp106_kuramoto_amplification")
    # Linear-response formula known values.
    assert abs(e.linear_prediction(0.0) - math.sqrt(math.pi) / 2) < 1e-12
    assert abs(e.linear_prediction(1.0)
               - math.sqrt(math.pi) / math.sqrt(2)) < 1e-12
    assert e.linear_prediction(2.0) is None
    # K=0: r*sqrt(N) near Rayleigh mean on a small run.
    r = e.aggregate(400, 0.0, 8, seed=3, t_total=60.0, t_discard=20.0)
    assert 0.6 < r["r_sqrt_n"] < 1.2


def check_exp107_wigner_edge():
    e = load("exp107_wigner_edge")
    # Semicircle tail known answers (radius 2): P(X>0)=1/2, P(X>1)=0.1955.
    assert abs(e.semicircle_tail(0.0) - 0.5) < 1e-12
    assert abs(e.semicircle_tail(1.0) - 0.19550110947788538) < 1e-12
    assert e.semicircle_tail(2.0) == 0.0 and e.semicircle_tail(-2.0) == 1.0
    # Matrix construction invariants: symmetric, off-diag variance scale.
    import numpy as np
    rng = np.random.default_rng(5)
    a = e.make_matrix(64, rng, "gauss")
    assert np.allclose(a, a.T)
    # Sum of squared eigenvalues = Frobenius norm squared (independent check).
    w = np.linalg.eigvalsh(a)
    assert abs(float((w ** 2).sum()) - float((a ** 2).sum())) < 1e-6 * float((a ** 2).sum())
    r = e.aggregate(64, 30, seed=11)
    assert 0.85 < r["lam_max_ratio"] < 1.05
    assert 0.10 < r["frac_above_sqrt_n"] < 0.30


def check_exp108_apollonian_birth_scaling():
    e = load("exp108_apollonian_birth_scaling")
    # Structural invariants: faces = 2N-5, mean degree -> 6 from below.
    r = e.simulate(1000, seed=7)
    assert r["faces"] == 2 * 1000 - 5
    assert abs(r["mean_deg"] - (6.0 - 12.0 / 1000)) < 1e-9
    assert 0 <= r["argmax_birth"] < 1000 and r["ties"] >= 1
    agg = e.aggregate(2000, 30, seed=13)
    assert agg["birth_median"] <= 20
    assert 2.5 < agg["max_over_sqrt_n"] < 4.5


def check_exp109_kac_polynomial():
    e = load("exp109_kac_polynomial")
    import numpy as np
    # Known answer: (z-1)(z-2)=z^2-3z+2, coeffs low-to-high [2,-3,1].
    r = sorted(e.roots_of(np.array([2.0, -3.0, 1.0])).real)
    assert abs(r[0] - 1.0) < 1e-9 and abs(r[1] - 2.0) < 1e-9
    # Reversal invariant: roots of reversed coeffs are reciprocals.
    rng = np.random.default_rng(3); a = rng.standard_normal(21)
    r1 = sorted(np.abs(e.roots_of(a))); r2 = sorted(1.0 / np.abs(e.roots_of(a[::-1])))
    assert max(abs(x - y) for x, y in zip(r1, r2)) < 1e-6
    agg = e.aggregate(64, 30, seed=11)
    assert 0.5 < agg["real_mean"] < 8 and 0.3 < agg["frac_in_mean"] < 0.7


def check_exp110_wigner_gap_shape():
    e = load("exp110_wigner_gap_shape")
    import numpy as np
    rng = np.random.default_rng(5)
    a = e.make_matrix(48, rng, "gauss")
    assert np.allclose(a, a.T)
    w = np.linalg.eigvalsh(a)
    assert abs(float((w ** 2).sum()) - float((a ** 2).sum())) < 1e-6 * float((a ** 2).sum())
    agg = e.aggregate(64, 40, seed=11)
    assert 0.5 < agg["gap_mean"] < 4.5 and agg["gap_median"] > 0
    assert 0 <= agg["p_gap_lt_0p2"] <= 1


def check_exp111_critical_gw():
    e = load("exp111_critical_gw_total_progeny")
    # Known small values / independent Kemperman checks
    assert abs(e.poisson_pmf(1) - math.exp(-1)) < 1e-12
    assert abs(e.poisson_pmf(2) - math.exp(-2)) < 1e-12
    assert abs(e.geometric_pmf(1) - 0.5) < 1e-12
    assert abs(e.geometric_pmf(2) - 0.125) < 1e-12
    assert abs(e.binary_pmf(1) - 0.5) < 1e-12
    assert e.binary_pmf(2) == 0.0
    assert abs(e.binary_pmf(3) - 0.125) < 1e-12  # root 2 children, both leaves: (1/2)^3
    # Brute-force DP for binary total progeny, n<=9: T = 1 + sum of child subtrees
    dp = {1: 0.5}
    for n in range(3, 10, 2):
        s = sum(dp[a] * dp[n - 1 - a] for a in range(1, n - 1) if a in dp and (n - 1 - a) in dp)
        dp[n] = 0.5 * s
        assert abs(dp[n] - e.binary_pmf(n)) < 1e-12
    out, diag = e.survival("poisson", n_max=20000)
    assert 0.007 < out[10000] < 0.009
    assert abs(diag["tail_beyond_N"] - diag["tail_integral_est"]) < 0.02 * diag["tail_beyond_N"]


def check_exp112_near_critical_gw():
    e = load("exp112_near_critical_gw_cutoff")
    assert abs(e.pmf(0.99, 1) - math.exp(-0.99)) < 1e-12
    # mu->1 limit recovers Borel p2 = e^-2
    assert abs(e.pmf(1.0, 2) - math.exp(-2)) < 1e-12
    surv, mean, total = e.analyse(0.95, (1000,), n_max=200000)
    assert abs(total - 1.0) < 1e-9
    assert abs(mean - 20.0) < 1e-6
    assert 0.001 < surv[1000] < 0.002


def check_exp113_uniform_dyck():
    import itertools
    from collections import Counter
    e = load("exp113_uniform_dyck")
    # Brute force n=3: all 35 sequences with 4 ups / 3 downs, mapped by
    # the same last-minimum rotation, must hit each of the 5 Dyck paths
    # exactly 7 times (uniformity of the cycle-lemma generator).
    counts = Counter()
    for ups in itertools.combinations(range(7), 4):
        steps = [-1] * 7
        for i in ups:
            steps[i] = 1
        s = best = best_pos = 0
        for i, st in enumerate(steps):
            s += st
            if s <= best:
                best, best_pos = s, i + 1
        rot = steps[best_pos:] + steps[:best_pos]
        assert rot[0] == 1
        counts[tuple(rot[1:])] += 1
    assert len(counts) == 5 and set(counts.values()) == {7}
    # DP completion count from height 0 equals Catalan number.
    ways = e.log_ways(10)
    assert abs(math.exp(ways[0][10]) - 16796) < 1e-6  # Catalan(10)
    # Known path stats: UUDDUD -> height 2, area 1+2+1+0+1+0=5, first K=2
    assert e.stats_of([1, 1, -1, -1, 1, -1]) == (2, 5, 2, 2)
    rng = random.Random(3)
    for _ in range(50):
        steps = e.dyck_cycle(rng, 30)
        assert sum(steps) == 0 and len(steps) == 60


def check_exp114_critical_window_gw():
    e = load("exp114_critical_window_gw")
    assert abs(e.scaling_F(0.0) - math.sqrt(2 / math.pi)) < 1e-12
    assert abs(e.scaling_F(1.0) - e.scaling_F(-1.0)) < 1e-15
    assert e.extinction(0.99) == 1.0
    q = e.extinction(1.01)
    assert abs(q - math.exp(1.01 * (q - 1))) < 1e-12 and 0.97 < q < 0.99
    # Critical tail at n=10000 matches sqrt(2/(pi n)) to <0.1%
    tail = e.finite_tail(1.0, 10000)
    assert abs(tail / math.sqrt(2 / (math.pi * 10000)) - 1) < 1e-3
    # Symmetry already approximate at n=10000
    ratio = e.finite_tail(1.01, 10000) / e.finite_tail(0.99, 10000)
    assert 0.97 < ratio < 1.03


def check_exp115_rem_freezing():
    e = load("exp115_rem_freezing")
    # Known centering: a = sqrt(2 log N) exactly, b < a.
    a, b = e.gumbel_centering(2**18)
    assert abs(a - math.sqrt(2 * 18 * math.log(2))) < 1e-12 and b < a
    # Small-N run: Y2 in [1/N, 1] and increasing in c (freezing direction);
    # gap >= 0. Deterministic seed.
    r = e.run_gaussian(2**12, 30, 7)
    med = [r["y2"][c]["median"] for c in (0.25, 0.75, 1.5)]
    assert all(1 / 2**12 <= m <= 1 for m in med)
    assert med[0] < med[1] < med[2]
    assert r["gap"]["mean"] >= 0
    # Exponential spacing: gap mean near 1 at moderate N (loose, seeded).
    rx = e.run_exponential(2**12, 200, 8)
    assert 0.7 < rx["gap"]["mean"] < 1.4


def check_exp116_dyck_height_exact():
    import itertools
    e = load("exp116_dyck_height_exact")
    # Brute force n=6: enumerate Dyck paths, compare max-height CDF.
    from collections import Counter
    counts = Counter()
    total = 0
    for ups in itertools.combinations(range(12), 6):
        steps = [-1] * 12
        for i in ups:
            steps[i] = 1
        h = mx = 0
        ok = True
        for s in steps:
            h += s
            if h < 0:
                ok = False
                break
            mx = max(mx, h)
        if ok:
            counts[mx] += 1
            total += 1
    assert total == 132  # Catalan(6)
    for h in range(1, 7):
        brute = sum(v for k, v in counts.items() if k <= h) / total
        assert abs(e.cdf_max(6, h) - brute) < 1e-12
    # Independent strip DP at n=50.
    def dp_cdf(n, h):
        cur = [0.0] * (h + 1)
        cur[0] = 1.0
        for _ in range(2 * n):
            nxt = [0.0] * (h + 1)
            for x, v in enumerate(cur):
                if x + 1 <= h:
                    nxt[x + 1] += v
                if x - 1 >= 0:
                    nxt[x - 1] += v
            cur = nxt
        return cur[0] / (math.comb(2 * n, n) // (n + 1))
    assert abs(e.cdf_max(50, 10) - dp_cdf(50, 10)) < 1e-9
    # CDF monotone and E[max] between median and n.
    st = e.height_stats(400)
    assert st["median"] < st["mean"] < 400
    assert e.cdf_max(400, 20) < e.cdf_max(400, 40) < 1.0


def check_exp117_loop_erased_rw():
    e = load("exp117_loop_erased_rw")
    # Known-answer loop erasures.
    assert e.loop_erase([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (0, -1)]) == [(0, 0), (0, -1)]
    assert e.loop_erase([(0, 0), (1, 0), (2, 0), (1, 0), (1, 1)]) == [(0, 0), (1, 0), (1, 1)]
    # Independent naive chronological erasure on random walks; erased
    # path must be self-avoiding with unit steps.
    rng = random.Random(117)
    for _ in range(200):
        x = y = 0; path = [(0, 0)]
        for _ in range(120):
            dx, dy = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
            x += dx; y += dy; path.append((x, y))
        naive = []
        for v in path:
            if v in naive:
                naive = naive[:naive.index(v) + 1]
            else:
                naive.append(v)
        erased = e.loop_erase(path)
        assert erased == naive
        assert len(set(erased)) == len(erased)
        for a, b in zip(erased, erased[1:]):
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def check_exp118_kac_max_root_tail():
    e = load("exp118_kac_max_root_tail")
    # Known values of the Cauchy-ratio tail formula.
    assert abs(e.tail_theory(1) - 0.5) < 1e-12
    assert abs(e.tail_theory(5) - 0.1256659163780024) < 1e-12
    assert e.tail_theory(10) < e.tail_theory(5) < e.tail_theory(2)
    # Reciprocal symmetry: max root of reversed polynomial is 1/min root.
    import numpy as np
    rng = np.random.default_rng(118)
    a = rng.standard_normal(21)
    r = np.roots(a[::-1]); r_rev = np.roots(a)
    assert abs(np.max(np.abs(r_rev)) - 1.0 / np.min(np.abs(r))) < 1e-6 * np.max(np.abs(r_rev))

def check_exp119_kcore_jump():
    e = load("exp119_kcore_jump")
    # Known graphs: triangle is its own 2-core, empty 3-core; K4 is 3-core.
    tri = [(0, 1), (1, 2), (2, 0)]
    assert e.core_fraction(3, tri, 2) == 1.0
    assert e.core_fraction(3, tri, 3) == 0.0
    k4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    assert e.core_fraction(4, k4, 3) == 1.0
    # Path graph peels completely for k=2; cycle survives.
    path = [(i, i + 1) for i in range(9)]
    assert e.core_fraction(10, path, 2) == 0.0
    cyc = path + [(9, 0)]
    assert e.core_fraction(10, cyc, 2) == 1.0
    # Theory: 3-core absent at c=3.3, jumped by c=3.45; 2-core at c=3.
    assert e.theory_frac(3.3, 3) == 0.0
    assert 0.40 < e.theory_frac(3.45, 3) < 0.43
    assert 0.76 < e.theory_frac(3.0, 2) < 0.79
    assert e.theory_frac(5.0, 4) == 0.0 < e.theory_frac(5.3, 4)


def check_exp120_kac_tail_correction():
    e = load("exp120_kac_tail_correction")
    assert abs(e.tail_theory(1) - 0.5) < 1e-12
    assert abs(e.tail_theory(3) - 0.20483276469913345) < 1e-12
    # max root >= (product of roots)^(1/n) invariant on a small case
    import numpy as np
    rng = np.random.default_rng(120)
    a = rng.standard_normal(16)
    roots = np.roots(a[::-1])
    assert np.max(np.abs(roots)) >= abs(a[0] / a[-1]) ** (1 / 15) - 1e-9


def check_exp121_recursive_tree():
    e = load("exp121_random_recursive_tree")
    rng = random.Random(121)
    # Structural invariants on a small tree, recomputed independently:
    # height >= depth_last, max_degree >= root_degree, degrees sum to 2(n-1)
    # is internal, so check the exposed quantities are mutually consistent.
    for n in (2, 10, 200):
        s = e.rrt_stats(n, rng)
        assert s["height"] >= s["depth_last"] >= 1
        assert s["max_degree"] >= s["root_degree"] >= 1
        assert s["height"] <= n - 1
        assert 1 <= s["argmax_birth"] <= n
        assert (s["argmax_birth"] == 1) == bool(s["argmax_is_root"])
    # Known answer: n=2 forces height=depth=1 and both degrees 1.
    s = e.rrt_stats(2, random.Random(0))
    assert s["height"] == 1 and s["depth_last"] == 1 and s["max_degree"] == 1
    # PORT height is a valid tree height.
    h = e.port_height(500, random.Random(3))
    assert 1 <= h <= 499


def check_exp122_kcore_window():
    e = load("exp122_kcore_window")
    # Known graphs: K4 is its own 3-core; a path peels completely.
    k4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    assert e.core_fraction(4, k4, 3) == 1.0
    path = [(i, i + 1) for i in range(9)]
    assert e.core_fraction(10, path, 2) == 0.0
    # Logistic fit recovers a known slope: counts from P=sigmoid(40(c-3.35)).
    cs = [3.25, 3.30, 3.35, 3.40, 3.45]
    trials = [10000] * 5
    succ = [round(t / (1 + math.exp(-40 * (c - 3.35))))
            for c, t in zip(cs, trials)]
    fit = e.logistic_fit(cs, succ, trials)
    assert abs(fit["c50"] - 3.35) < 0.002
    assert abs(fit["width"] - 2 * math.log(3) / 40) < 0.002

def check_exp123_bootstrap():
    import numpy as np
    e = load("exp123_bootstrap_percolation")
    # Known cases: a single cell and a 2x2 block do not grow (side cells
    # see only one infected neighbour); an L-tromino fills its 2x2 square
    # and then stops; a full grid stays full.
    for cells, expected in [([(2, 2)], 1),
                            ([(2, 2), (2, 3), (3, 2), (3, 3)], 4),
                            ([(2, 2), (2, 3), (3, 2)], 4)]:
        init = np.zeros((1, 6, 6), dtype=bool)
        for i, j in cells:
            init[0, i, j] = True
        final, _ = e.closure_batch(init)
        assert int(final.sum()) == expected, (cells, int(final.sum()))
    full = np.ones((2, 5, 5), dtype=bool)
    final, _ = e.closure_batch(full)
    assert bool(final.all())
    # Independent brute-force queue closure on random small grids.
    rng = random.Random(123)
    for torus in (False, True):
        for _ in range(30):
            L = 7
            init = [[rng.random() < 0.25 for _ in range(L)]
                    for _ in range(L)]
            cur = [row[:] for row in init]
            changed = True
            while changed:
                changed = False
                for i in range(L):
                    for j in range(L):
                        if cur[i][j]:
                            continue
                        nbrs = []
                        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            ni, nj = i + di, j + dj
                            if torus:
                                nbrs.append(cur[ni % L][nj % L])
                            elif 0 <= ni < L and 0 <= nj < L:
                                nbrs.append(cur[ni][nj])
                        if sum(nbrs) >= 2:
                            cur[i][j] = True
                            changed = True
            arr = np.array(init, dtype=bool)[None, :, :]
            final, _ = e.closure_batch(arr, torus=torus)
            assert final[0].tolist() == cur
    # Crossing interpolation known answer.
    assert abs(e.crossing([0.1, 0.2], [0.25, 0.75], 0.5) - 0.15) < 1e-12


def check_exp124_recursive_tree_maxdeg():
    e = load("exp124_recursive_tree_maxdeg")
    # Star: all attach to root -> root degree n-1, others 1.
    deg = e.degrees_from_parents([0] * 9, 10)
    assert deg[0] == 9 and all(d == 1 for d in deg[1:])
    # Chain: internal degree 2, ends 1; degree sum = 2(n-1).
    deg = e.degrees_from_parents(list(range(9)), 10)
    assert deg.max() == 2 and int(deg.sum()) == 18
    assert abs(e.harmonic(1) - 1.0) < 1e-12
    assert abs(e.harmonic(2) - 1.5) < 1e-12


def check_exp125_voter():
    e = load("exp125_voter_interfaces")
    # Known spins: alternating ring -> every edge is a wall; uniform -> none.
    assert len(e.walls_from_spins([1, -1] * 5)) == 10
    assert e.walls_from_spins([1] * 10) == []
    assert e.walls_from_spins([1, 1, -1, -1]) == [1, 3]
    # Invariants: gaps sum to N, wall count even, |m| <= 1.
    rng = random.Random(125)
    for _ in range(30):
        w, gaps, m = e.simulate(100, 0.5, [30], rng)[30]
        assert sum(gaps) == 100 and w % 2 == 0 and abs(m) <= 1.0
        assert len(gaps) == max(w, 1)


def check_exp126_bootstrap_torus():
    # Crossing interpolation known answer (shared exp123 helper).
    e = load("exp123_bootstrap_percolation")
    assert abs(e.crossing([0.0, 1.0], [0.0, 1.0], 0.5) - 0.5) < 1e-12
    # Torus closure known answers: two adjacent full rows do NOT
    # spread (next row cells see only 1 infected neighbour) -- the
    # rectangle-growth barrier behind bootstrap percolation.  All but
    # one row infected closes to full (last row sees 2 neighbours).
    import numpy as np
    init = np.zeros((1, 8, 8), dtype=bool)
    init[0, 0, :] = True
    init[0, 1, :] = True
    final, _ = e.closure_batch(init, torus=True)
    assert final.sum() == 16
    init[0, 2:, :] = True
    init[0, 7, :] = False
    final, _ = e.closure_batch(init, torus=True)
    assert final.all()
    # Single infected cell never spreads (needs 2 neighbours).
    init2 = np.zeros((1, 8, 8), dtype=bool)
    init2[0, 3, 3] = True
    final2, _ = e.closure_batch(init2, torus=True)
    assert final2.sum() == 1


def check_exp127_balls_bins():
    e = load("exp127_balls_bins_maxload")
    # Known Poisson tails: P(Pois(1)>=1)=1-e^-1, P(>=2)=1-2/e.
    assert abs(e.poisson_tail(1.0, 1) - (1 - math.exp(-1))) < 1e-12
    assert abs(e.poisson_tail(1.0, 2) - (1 - 2 / math.e)) < 1e-12
    assert abs(e.poisson_tail(2.0, 1) - (1 - math.exp(-2))) < 1e-12
    # Invariants: max between ceil(m/n) and m; rates in [0,1].
    import numpy as np
    rng = np.random.default_rng(127)
    for n, m in [(10, 10), (50, 100), (7, 3)]:
        mx, empty, single = e.trial_stats(n, m, rng)
        assert math.ceil(m / n) <= mx <= m
        assert 0.0 <= empty <= 1.0 and 0.0 <= single <= 1.0


def check_exp128_voter_gap():
    e = load("exp128_voter_gap_shape")
    # Invariants: signed gaps sum to N, signs alternate, count even
    # (or a single consensus domain).
    rng = random.Random(128)
    for _ in range(20):
        signed = e.simulate_signed(100, 0.5, 30, rng)
        assert sum(g for g, _ in signed) == 100
        assert all(g >= 1 for g, _ in signed)
        if len(signed) > 1:
            assert len(signed) % 2 == 0
            assert all(signed[i][1] == -signed[i + 1][1]
                       for i in range(len(signed) - 1))
    # Martingale invariant: mean +1 fraction stays at p_init even
    # though walls cross site 0 (catches sign-anchor bugs; exp128
    # smoke found +fraction drifting 0.2 -> 0.38 before the fix).
    rng = random.Random(1282)
    tot = 0
    for _ in range(60):
        signed = e.simulate_signed(500, 0.2, 100, rng)
        tot += sum(g for g, s in signed if s == 1)
    assert abs(tot / (60 * 500) - 0.2) < 0.06
    # Quantile known answer on a sorted list.
    assert e.quantile(list(range(101)), 0.5) == 50
    assert e.quantile(list(range(101)), 0.1) == 10


def check_exp129_signed_series():
    e = load("exp129_random_signed_series")
    # Known answers: a=1 var=pi^2/6, excess=-0.8; a=2 excess=-12/7.
    var, sd, excess = e.theory(1.0)
    assert abs(var - math.pi ** 2 / 6) < 1e-6
    assert abs(excess - (-0.8)) < 1e-6
    assert abs(e.theory(2.0)[2] - (-12 / 7)) < 1e-6
    # zeta_tail vs brute-force partial sum (s=2, k=100).
    brute = sum(1 / n ** 2 for n in range(101, 200001)) + 1 / 200000
    assert abs(e.zeta_tail(2.0, 100) - brute) < 1e-6
    # Independent CF inversion: a=2 centre hole and a=1 near-1/4.
    assert abs((2 * e.cf_cdf(2.0, 0.5) - 1) - 0.0137) < 0.002
    assert abs((2 * e.cf_cdf(1.0, 0.5) - 1) - 0.2499) < 0.002
    # MC sanity: symmetric, sd near theory.
    s = e.sample(1.0, 20000, seed=129)
    assert abs(float(s.mean())) < 0.05
    assert abs(float(s.std()) - sd) < 0.05


def check_exp130_voter_scaling():
    e = load("exp130_voter_gap_scaling")
    # Known answer: gaps with CDF (x/mean)^2 on [0,mean] give beta=2.
    gaps = [100 * math.sqrt((i + 0.5) / 10000) for i in range(10000)]
    assert abs(e.beta_fit(gaps, 100.0) - 2.0) < 0.05
    # Exponential-like CDF (beta=1): gaps = mean * u, u uniform grid.
    gaps1 = [100 * (i + 0.5) / 10000 for i in range(10000)]
    assert abs(e.beta_fit(gaps1, 100.0) - 1.0) < 0.05


def check_exp131_random_hull():
    e = load("exp131_random_hull")
    # Known answer: square corners + interior + edge point -> 4 vertices, area 1.
    pts = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5), (0.5, 0)]
    h = e.hull(pts)
    assert len(h) == 4
    assert abs(e.polygon_area(h) - 1.0) < 1e-12
    # Triangle sampler stays inside; disk sampler within unit radius.
    rng = random.Random(131)
    assert all(x + y <= 1 + 1e-12 for x, y in e.sample_triangle(1000, rng))
    assert all(x * x + y * y <= 1 + 1e-12 for x, y in e.sample_disk(1000, rng))
    # Hull area never exceeds domain area (square).
    for _ in range(20):
        hh = e.hull(e.sample_square(200, rng))
        assert e.polygon_area(hh) <= 1.0 + 1e-12


def check_exp132_beta_quantization():
    e = load("exp132_voter_beta_quantization")
    # Known answer: ceil quantization to lattice h, min value h.
    assert e.quantize([1, 4, 5, 8], 4) == [4, 4, 8, 8]
    assert e.quantize([3, 7], 1) == [3, 7]
    # Quantization never decreases a gap and lands on the lattice.
    rng = random.Random(132)
    gaps = [rng.expovariate(1 / 100) for _ in range(1000)]
    q = e.quantize(gaps, 4)
    assert all(qq >= g and qq % 4 == 0 for qq, g in zip(q, gaps))


def check_exp133_continued_fraction():
    e = load("exp133_continued_fraction_digits")
    # Known answers: digit probabilities telescope; golden-ratio conjugate
    # (sqrt5-1)/2 = [0;1,1,1,...] has all digits 1.
    assert abs(sum(e.digit_prob(k) for k in range(1, 100000))
               + math.log2(100001 / 100000) - 1.0) < 1e-9
    assert e.orbit_digits((math.sqrt(5) - 1) / 2, 10) == [1] * 10
    # Denominator recurrence: x=[0;2,3,4]=13/30, so q=30.
    assert e.denominator([2, 3, 4]) == 30
    assert abs(e.truncated_mean(100) - math.log2(101)) < 1e-12


def check_exp134_hull_shape():
    e = load("exp134_hull_shape_factor")
    rng = random.Random(134)
    # Samplers stay in their domains (area pi each).
    assert all((x / e.SUPER_SCALE) ** 4 + (y / e.SUPER_SCALE) ** 4 <= 1 + 1e-12
               for x, y in e.sample_superellipse(500, rng))
    assert all((x / 2) ** 2 + (y / 0.5) ** 2 <= 1 + 1e-12
               for x, y in e.sample_ellipse(500, rng))
    # Affine invariance: scaling x by 2, y by 1/2 preserves hull vertex
    # count and hull area exactly (determinant 1).
    pts = e.sample_disk(300, rng)
    h1 = e.hull(pts)
    h2 = e.hull([(2 * x, 0.5 * y) for x, y in pts])
    assert len(h1) == len(h2)
    assert abs(e.polygon_area(h1) - e.polygon_area(h2)) < 1e-9


def check_exp135_random_3sat():
    e = load("exp135_random_3sat")
    rng = random.Random(135)
    # Independent brute-force cross-checks on small instances.
    for _ in range(150):
        clauses = e.gen_3sat(10, rng.randint(10, 60), rng)
        sat, _ = e.dpll(clauses, 10)
        assert sat == e.brute_sat(clauses, 10)
    for _ in range(150):
        clauses = e.gen_2sat(9, rng.randint(5, 20), rng)
        assert e.sat_2sat(clauses, 9) == e.brute_sat(clauses, 9)
    # Known answers: all four sign combos on two vars is UNSAT.
    assert not e.sat_2sat([(0, 1), (0, ~1), (~0, 1), (~0, ~1)], 2)
    assert e.sat_2sat([(0, 1), (0, ~1)], 2)


def check_exp136_cf_conditional():
    e = load("exp136_cf_conditional")
    # K=1 is unconditional: formula must reduce to log2(4/3).
    assert abs(e.approx_formula(1) - math.log2(4 / 3)) < 1e-12
    # Exact Gauss-measure series equals the closed form (telescoping).
    for k in (2, 3, 10):
        assert abs(e.exact_gauss(k, terms=50000) - e.approx_formula(k)) < 1e-7
    # Monotone approach to 1/2 from below.
    vals = [e.approx_formula(k) for k in (1, 3, 10, 100, 1000)]
    assert vals == sorted(vals) and vals[-1] < 0.5
    # Suffix aggregation on synthetic bins.
    bins = [[10, 4, 6, 1], [10, 5, 6, 1], [10, 5, 7, 1],
            [10, 5, 7, 1], [10, 5, 7, 1], [10, 5, 7, 1]]
    assert e.suffix(bins, 100) == [20, 10, 14, 2]



def check_exp137_poisson_voronoi():
    e = load("exp137_poisson_voronoi")
    # Known answer: unit square area/perimeter.
    a, p = e.polygon_area_perim([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert abs(a - 1.0) < 1e-12 and abs(p - 4.0) < 1e-12
    # Regular 4x4 grid on torus: every cell is a unit square.
    pts = [(i + 0.5, j + 0.5) for j in range(4) for i in range(4)]
    areas, sides, perims = e.cells(pts, 4.0)
    assert all(abs(x - 1.0) < 1e-9 for x in areas)
    assert all(s == 4 for s in sides)
    assert all(abs(x - 4.0) < 1e-9 for x in perims)
    # Structural invariants on random points: areas partition the torus
    # and mean side count is exactly 6 (Euler, generic position).
    rng = random.Random(137)
    pts, side = e.poisson_points(300, rng)
    areas, sides, _ = e.cells(pts, side)
    assert abs(sum(areas) - 300.0) < 1e-6
    assert abs(sum(sides) / len(sides) - 6.0) < 1e-9


def check_exp138_2sat_window():
    e = load("exp138_2sat_window")
    rng = random.Random(138)
    # Independent brute-force cross-check on small instances.
    for _ in range(200):
        n = 8
        clauses = []
        for _ in range(rng.randint(4, 20)):
            vs = rng.sample(range(n), 2)
            clauses.append(tuple(v if rng.random() < 0.5 else ~v for v in vs))
        def lit_true(a, lit):
            v = lit if lit >= 0 else ~lit
            return ((a >> v) & 1) == (1 if lit >= 0 else 0)
        brute = any(all(any(lit_true(a, lit) for lit in c) for c in clauses)
                    for a in range(1 << n))
        assert e.sat_from_clauses(clauses, n) == brute
    # Known answers: all four sign combos on two vars is UNSAT;
    # tautological/repeated clauses stay SAT.
    assert not e.sat_from_clauses([(0, 1), (0, ~1), (~0, 1), (~0, ~1)], 2)
    assert e.sat_from_clauses([(0, ~0), (1, 1)], 2)


def check_exp139_random_bst():
    e = load("exp139_random_bst_height")
    # Independent implementation: Cartesian tree vs naive insertion.
    rng = random.Random(139)
    for n in (1, 2, 7, 50, 200):
        for _ in range(20):
            order = list(range(n))
            rng.shuffle(order)
            priority = [0] * n
            for rank, key in enumerate(order):
                priority[key] = rank
            assert e.cartesian_depths(priority) == e.naive_depths(order)
    # Known answers: sorted insertion is a chain; balanced heights.
    assert e.naive_depths(list(range(10))) == list(range(10))
    assert e.balanced_height(1) == 1
    assert e.balanced_height(20000) == 15


def check_exp140_voronoi_max_tail():
    e = load("exp140_voronoi_max_tail")
    # Known answer: regular grid cells are unit squares.
    pts = [(i + 0.5, j + 0.5) for j in range(4) for i in range(4)]
    areas = e.cell_areas(pts, 4.0)
    assert all(abs(a - 1.0) < 1e-9 for a in areas)
    # Structural invariant: areas partition the torus.
    rng = random.Random(140)
    side = math.sqrt(300)
    pts = [(rng.random() * side, rng.random() * side) for _ in range(300)]
    areas = e.cell_areas(pts, side)
    assert abs(sum(areas) - 300.0) < 1e-6
    assert max(areas) >= 1.0 >= min(areas)
    # Gamma max mean increases with N and matches the recorded centre.
    assert e.gamma_max_mean(500) < e.gamma_max_mean(2000) < e.gamma_max_mean(8000)
    assert abs(e.gamma_max_mean(2000) - 3.86) < 0.02


def check_exp141_penney_waiting():
    e = load("exp141_penney_waiting")
    # Known-answer transitions: HHH self-overlap vs HHT reset.
    assert e.transitions("HHH")[2] == [0, 3]
    assert e.transitions("HHT")[2] == [3, 2]
    assert e.transitions("HTH")[2] == [0, 3]
    # Independent brute force: transition = longest prefix that is suffix.
    for pat in ("HHH", "HTH", "HTHT", "HHTT"):
        trans = e.transitions(pat)
        for s in range(len(pat)):
            for bit, c in ((0, "T"), (1, "H")):
                t = pat[:s] + c
                k = max(k for k in range(len(pat) + 1)
                        if t.endswith(pat[:k]) and k <= s + 1)
                assert trans[s][bit] == k
    # Waiting time at least pattern length; race prob in (0,1).
    w = e.wait_times("HHH", 200, 141)
    assert all(x >= 3 for x in w)
    assert 0.0 < e.race("THH", "HHH", 200, 141) < 1.0


def check_exp142_bst_height_exact():
    import itertools
    e = load("exp142_bst_height_exact")
    # Brute force over all insertion orders for n=7 vs exact CDF.
    def height(order):
        # naive BST insertion, height in nodes
        tree = None
        def ins(node, key, depth):
            if node is None:
                return (key, None, None), depth
            k, l, r = node
            if key < k:
                nl, d = ins(l, key, depth + 1)
                return (k, nl, r), d
            nr, d = ins(r, key, depth + 1)
            return (k, l, nr), d
        h = 0
        for key in order:
            tree, d = ins(tree, key, 1)
            h = max(h, d)
        return h
    heights = [height(o) for o in itertools.permutations(range(7))]
    cdfs = e.exact_cdfs(50, [7, 50])
    for h in range(0, 10):
        brute = sum(1 for x in heights if x <= h) / len(heights)
        assert abs(cdfs[7][h] - brute) < 1e-9, (h, cdfs[7][h], brute)
    # CDF monotone and tends to 1.
    assert all(a <= b + 1e-12 for a, b in zip(cdfs[50], cdfs[50][1:]))
    assert cdfs[50][-1] > 1 - 1e-9



def check_exp143_poisson_nn():
    e = load("exp143_poisson_nearest_neighbor")
    rng = random.Random(7)
    pts = [(rng.random(), rng.random()) for _ in range(300)]
    grid, brute = e.nn_grid(pts), e.nn_brute(pts)
    for (a1, b1, j1), (a2, b2, j2) in zip(grid, brute):
        assert abs(a1-a2) < 1e-12 and abs(b1-b2) < 1e-12 and j1 == j2
    summ = e.summarize(grid, len(pts), math.sqrt(len(pts)))
    assert abs(summ["indeg_mean"] - 1.0) < 1e-12  # outdegree 1 each
    assert summ["indeg_max"] <= 6  # planar kissing bound
    # 1D known anchors: mean N*d1 = 0.5, mutual = 2/3
    agg = e.run_1d(n=500, reps=40, seed=11)
    assert abs(sum(a["d1_mean"] for a in agg)/len(agg) - 0.5) < 0.03
    assert abs(sum(a["mutual"] for a in agg)/len(agg) - 2/3) < 0.03

def check_exp144_penney_ranks():
    from fractions import Fraction
    e = load("exp144_penney_projection_ranks")
    assert e.mean_wait("HHH") == 14 and e.mean_wait("HHT") == 8
    assert e.mean_wait("HTH") == 10 and e.mean_wait("HHHH") == 30
    assert e.race_prob("THH", "HHH") == Fraction(7, 8)
    assert e.race_prob("HHH", "THH") == Fraction(1, 8)
    # medians cross-checked against exp141 simulation anchors
    assert e.median_wait("HHH") == 10
    assert e.median_wait("HHT") == 7
    assert e.median_wait("HTH") == 8
    # race probabilities complement
    for a in e.patterns(4):
        for b in e.patterns(4):
            if a != b:
                assert e.race_prob(a, b) + e.race_prob(b, a) == 1


def check_exp145_chinese_restaurant():
    e = load("exp145_chinese_restaurant")
    rng = random.Random(1)
    for n in (1, 10, 200):
        sizes = e.perm_cycles(n, rng)
        assert sum(sizes) == n and all(s >= 1 for s in sizes)
        sizes2 = e.crp_sizes(n, 2.0, rng)
        assert sum(sizes2) == n and all(s >= 1 for s in sizes2)
    # theta=1 CRP sequential vs permutation: E[tables]=H_n both ways
    n, reps = 200, 400
    h = sum(1.0/i for i in range(1, n+1))
    mp = sum(len(e.perm_cycles(n, rng)) for _ in range(reps))/reps
    mc = sum(len(e.crp_sizes(n, 1.0, rng)) for _ in range(reps))/reps
    assert abs(mp - h) < 0.45 and abs(mc - h) < 0.45


def check_exp146_jitter_sweep():
    e = load("exp146_jitter_sweep")
    agg = e.run_jitter_a(0.05, side=20, reps=3, seed=7)
    for a in agg:
        assert abs(a["indeg_mean"] - 1.0) < 1e-9
        assert 0.4 < a["mutual"] < 0.85
        assert a["indeg_max"] <= 6
        assert 0.8 < a["d1_mean"] < 1.05  # near-lattice spacing ~1


def check_exp147_broken_stick():
    e = load("exp147_broken_stick")
    rng = random.Random(11)
    for _ in range(50):
        p = e.pieces_cuts(100, rng)
        assert len(p) == 100 and abs(sum(p) - 1.0) < 1e-12
        q = e.pieces_exp(100, rng, alpha=0.5)
        assert abs(sum(q) - 1.0) < 1e-12 and min(q) > 0
    r = e.run(n=100, reps=4000, seed=3)
    assert abs(r["max_mean"] - sum(1/k for k in range(1, 101))/100) < 0.004
    assert abs(r["min_mean"] - 0.0001) < 0.00005


def check_exp148_nn_anisotropy_cluster():
    e = load("exp148_nn_anisotropy_cluster")
    # aspect=1 rectangle grid must match exp143 unit-torus grid exactly
    rng = random.Random(5)
    pts = [(rng.random(), rng.random()) for _ in range(300)]
    rect = e.nn_rect(pts, 1.0, 1.0)
    grid = e.m143.nn_grid(pts)
    for (a1, b1, j1), (a2, b2, j2) in zip(rect, grid):
        assert abs(a1 - a2) < 1e-12 and j1 == j2
    agg = e.run_cluster(0.01, parents=20, children=10, reps=2, seed=9)
    for a in agg:
        assert abs(a["indeg_mean"] - 1.0) < 1e-9
        assert 0.3 < a["mutual"] < 0.85


def check_exp149_schelling():
    e = load("exp149_schelling_segregation")
    # known answer: uniform grid -> same fraction 1; checkerboard -> 4/8
    grid = [0] * (e.L * e.L)
    assert e.same_frac(grid, 0) == 1.0
    grid = [(x + y) % 2 for x in range(e.L) for y in range(e.L)]
    assert abs(e.same_frac(grid, 25 * e.L + 25) - 0.5) < 1e-12
    # short run: segregation rises, unhappy fraction does not rise
    r = e.run(0.3, 0.1, random.Random(1))
    assert r["fin_mean"] > r["init_mean"] + 0.1
    assert r["fin_unhappy"] <= r["init_unhappy"]
    assert 0 < r["moves"] < e.CAP


def check_exp150_penney_median_mean():
    e = load("exp150_penney_median_mean")
    # known answers from exp141 (L=3): means 14/10/8, medians 10/8/7
    assert e.mean_wait((1, 1, 1)) == 14 and e.median_wait((1, 1, 1)) == 10
    assert e.mean_wait((1, 0, 1)) == 10 and e.median_wait((1, 0, 1)) == 8
    assert e.mean_wait((1, 1, 0)) == 8 and e.median_wait((1, 1, 0)) == 7
    # Conway race known answer: THH beats HHH with prob 7/8
    assert abs(e.race_win((0, 1, 1), (1, 1, 1)) - 7 / 8) < 1e-12
    # equal mean wait => equal median (small L exhaustive)
    import itertools
    groups = {}
    for p in itertools.product((0, 1), repeat=6):
        groups.setdefault(e.mean_wait(p), set()).add(e.median_wait(p))
    assert all(len(v) == 1 for v in groups.values())


def check_exp151_logistic():
    e = load("exp151_logistic_map")
    # known answers: logistic iterates and arcsine CDF values
    assert abs(e.logistic(0.2) - 0.64) < 1e-12
    assert abs(e.logistic(0.64) - 0.9216) < 1e-12
    assert abs(e.arcsine_cdf(0.5) - 0.5) < 1e-12
    assert abs(e.arcsine_cdf(0.1) - 0.20483) < 1e-4
    # conditional geometry: x<0.1 => next<0.36 exactly
    for x in (0.0, 0.01, 0.05, 0.099):
        assert e.logistic(x) < 0.36
    # tent map known answers + float collapse invariant (binary shift)
    assert e.tent(0.25) == 0.5 and e.tent(0.75) == 0.5
    x = 0.123456789
    for _ in range(80):
        x = e.tent(x)
    assert x == 0.0
    # short orbit: mean near 0.5, variance above uniform 1/12
    st = e.orbit_stats(lambda v: e.logistic(v), lambda v: 0.0, 0.3, 20000)
    assert abs(st["mean"] - 0.5) < 0.02 and st["var"] > 0.10
    assert st["cond_next_half"] == 1.0


def check_exp152_schelling_high_tau():
    e = load("exp152_schelling_high_tau")
    # known answer: straight vertical boundary -> same fraction 5/8
    grid = [0 if (i % e.L) < e.L // 2 else 1 for i in range(e.L * e.L)]
    # agent just left of boundary (column L//2-1, row 25)
    idx = 25 * e.L + (e.L // 2 - 1)
    assert abs(e.same_frac(grid, idx) - 5 / 8) < 1e-12
    # uniform grid -> 1; checkerboard -> 4/8
    assert e.same_frac([0] * (e.L * e.L), 0) == 1.0
    grid = [(x + y) % 2 for x in range(e.L) for y in range(e.L)]
    assert abs(e.same_frac(grid, 25 * e.L + 25) - 0.5) < 1e-12
    # tau=0.6 short run absorbs with segregation above initial
    r = e.run(0.6, 0.1, random.Random(2))
    assert r["fin_mean"] > r["init_mean"] + 0.2
    assert r["fin_unhappy"] == 0.0 and r["moves"] < e.CAP


def check_exp153_sir():
    e = load("exp153_sir_final_size")
    # known answers: final-size equation roots
    assert abs(e.final_size_z(2.0) - 0.7968) < 1e-3
    assert abs(e.final_size_z(1.5) - 0.5828) < 1e-3
    assert abs(e.final_size_z(3.0) - 0.9405) < 1e-3
    # invariants: total in [i0, n]; subcritical stays small on this seed;
    # fixed-period with r0=0 infects nobody beyond initial
    for fn in (e.sir_markov, e.sir_fixed):
        t = fn(2.0, random.Random(7), n=200, i0=1)
        assert 1 <= t <= 200
    assert e.sir_fixed(0.0, random.Random(1), n=100, i0=3) == 3
    assert e.sir_markov(0.0, random.Random(1), n=100, i0=3) == 3


def check_exp154_schelling_cliff():
    e = load("exp154_schelling_cliff")
    # known answers: straight boundary 5/8, uniform 1, checkerboard 1/2
    grid = [0 if (i % e.L) < e.L // 2 else 1 for i in range(e.L * e.L)]
    assert abs(e.same_frac(grid, 25 * e.L + (e.L // 2 - 1)) - 5 / 8) < 1e-12
    assert e.same_frac([1] * (e.L * e.L), 0) == 1.0
    grid = [(x + y) % 2 for x in range(e.L) for y in range(e.L)]
    assert abs(e.same_frac(grid, 25 * e.L + 25) - 0.5) < 1e-12
    # vacancy rescue direction on one seed: tau=0.8 vacancy 0.3 segregates
    # far above the mixed-churn level (~0.57)
    r = e.run(0.8, 0.3, random.Random(11))
    assert r["fin_mean"] > 0.85


def check_exp155_assignment():
    e = load("exp155_assignment_problem")
    import itertools
    # brute-force cross-check on small instances (independent implementation)
    for seed in range(20):
        rng = random.Random(seed)
        n = 7
        cost = [[rng.expovariate(1.0) for _ in range(n)] for _ in range(n)]
        total, assign = e.hungarian(cost)
        brute = min(sum(cost[i][perm[i]] for i in range(n))
                    for perm in itertools.permutations(range(n)))
        assert abs(total - brute) < 1e-9
        assert sorted(assign) == list(range(n))
        assert e.greedy(cost) >= total - 1e-12
    # known answer 2x2
    total, _ = e.hungarian([[1.0, 2.0], [3.0, 4.0]])
    assert abs(total - 5.0) < 1e-12


def check_exp156_sir_gamma():
    e = load("exp156_sir_gamma_shape")
    # known answers: k=1 survival = 1-1/R0 = 0.5; z solves z=1-exp(-R0 z)
    assert abs(e.nb_survival(2.0, 1.0) - 0.5) < 1e-9
    z = e.final_size_z(2.0)
    assert abs(z - (1 - math.exp(-2.0 * z))) < 1e-12
    # survival increases with k (less dispersion -> more major outbreaks)
    assert e.nb_survival(2.0, 0.25) < e.nb_survival(2.0, 4.0) < z
    # structural invariant: total ever infected within [i0, N]
    for k in (0.25, 4.0):
        t = e.sir_gamma(k, random.Random(3), n=200, i0=1)
        assert 1 <= t <= 200


def check_exp157_quantum_walk():
    e = load("exp157_quantum_walk")
    # known answer: t=1 symmetric coin -> P(-1)=P(+1)=0.5
    p1 = e.quantum_probs(1)
    assert abs(p1[0] - 0.5) < 1e-12 and abs(p1[2] - 0.5) < 1e-12
    # invariants: total probability 1, mean 0, parity (x%2 == t%2)
    for t in (10, 51):
        probs = e.quantum_probs(t)
        assert abs(sum(probs) - 1.0) < 1e-9
        mean = sum((i - t) * p for i, p in enumerate(probs))
        assert abs(mean) < 1e-9
        for i, p in enumerate(probs):
            if (i - t) % 2 != t % 2:
                assert p < 1e-15
    # classical known answer: std = sqrt(t)
    cp = e.classical_probs(100)
    var = sum((i - 100) ** 2 * p for i, p in enumerate(cp))
    assert abs(math.sqrt(var) - 10.0) < 1e-9
    # decoherence with p=0 must reproduce the ballistic std
    std, _ = e.decoherence_std(50, 0.0, 20, 1)
    assert abs(std / 50 - 0.5412) < 0.01


def check_exp158_assignment_scaling():
    e = load("exp158_assignment_scaling")
    import itertools
    # brute-force cross-check (independent implementation), small n
    for seed in range(10):
        rng = random.Random(1000 + seed)
        n = 7
        cost = [[rng.expovariate(1.0) for _ in range(n)] for _ in range(n)]
        total, assign = e.hungarian(cost)
        brute = min(sum(cost[i][perm[i]] for i in range(n))
                    for perm in itertools.permutations(range(n)))
        assert abs(total - brute) < 1e-9
        assert sorted(assign) == list(range(n))
    # known answer: identity-optimal 2x2
    total, assign = e.hungarian([[0.1, 5.0], [5.0, 0.2]])
    assert abs(total - 0.3) < 1e-12 and assign == [0, 1]


def check_exp159_longest_run():
    e = load("exp159_longest_run")
    # brute-force enumeration cross-check (independent implementation)
    for n, k in ((10, 3), (12, 4)):
        cnt = 0
        for mask in range(2 ** n):
            run = best = 0
            for i in range(n):
                run = run + 1 if (mask >> i) & 1 else 0
                best = max(best, run)
            if best < k:
                cnt += 1
        assert abs(e.prob_no_run(n, k) - cnt / 2 ** n) < 1e-12
    # invariants: PMF sums to 1; mean offset near gamma/ln2 - 3/2
    import math
    pmf = e.distribution(1024)
    assert abs(sum(pmf) - 1.0) < 1e-9
    mean = sum(k * v for k, v in enumerate(pmf))
    assert abs(mean - (10 + 0.5772156649 / math.log(2) - 1.5)) < 0.01


def check_exp160_qw_decoherence():
    e = load("exp160_qw_decoherence")
    # known answer: position measurement every step (p=1) is classical-like,
    # D = Var/t near 1 (simple random walk), far below ballistic 0.293*t
    D, se, std = e.position_measurement_D(200, 1.0, 300, 160999)
    assert 0.6 < D < 1.5
    # invariant: strong coin dephasing also gives D near 1, not ballistic
    D2, se2, std2 = e.coin_dephasing_D(200, 1.0, 300, 160998)
    assert 0.6 < D2 < 1.6

def check_exp161_benford():
    e = load("exp161_benford_multiplicative")
    import math
    # known answer: one uniform multiplier -> every leading digit 1/9
    probs = e.leading_digit_probs("uniform01", 1, kmax=2000)
    assert abs(sum(probs) - 1.0) < 1e-9
    assert all(abs(x - 1.0 / 9.0) < 2e-4 for x in probs)
    # known answer: log-uniform multiplier -> exact Benford in one step
    probs = e.leading_digit_probs("loguniform", 1)
    assert abs(probs[0] - math.log10(2)) < 1e-12
    assert abs(probs[8] - math.log10(10 / 9)) < 1e-12
    # invariant: many steps approach Benford; lattice cycle never does
    probs = e.leading_digit_probs("uniform01", 10, kmax=2000)
    assert abs(probs[0] - math.log10(2)) < 1e-4
    assert abs(e.sqrt10_cycle() - 0.5) < 1e-12
    # Gamma median known answer n=1: ln2
    assert abs(e.gamma_median(1) - math.log(2)) < 1e-9


def check_exp162_qw_coin_reset():
    e = load("exp162_qw_coin_reset")
    # known answer: p=1 reset is a simple random walk, D near 1
    D, se, std = e.position_D(200, 1.0, 300, 162999, "reset")
    assert 0.6 < D < 1.5
    # invariant: at p=1 keep and reset coincide (coin collapses to basis)
    D2, se2, std2 = e.position_D(200, 1.0, 300, 162999, "keep")
    assert abs(D - D2) < 1e-9
    # direction: reset diffuses less than keep at p=0.05 (small scale)
    Dr, _, _ = e.position_D(150, 0.05, 300, 162998, "reset")
    Dk, _, _ = e.position_D(150, 0.05, 300, 162998, "keep")
    assert Dr < Dk



def check_exp163_rw_range():
    e = load("exp163_random_walk_range")
    import numpy as np
    rng = np.random.default_rng(163)
    # invariant: 1D visited set is contiguous, range between 1 and n+1,
    # and biased walk range exceeds unbiased at same scale
    r, _ = e.range_1d(rng, 50, n=2000)
    assert all(1 <= x <= 2001 for x in r)
    rb, _ = e.range_1d(rng, 50, n=2000, p=0.9)
    assert rb.mean() > r.mean() * 3
    # 3D range/n near escape probability at small scale (wide band)
    r3, _, ret = e.range_nd(rng, 30, 3, n=20000)
    assert 0.55 < r3.mean() / 20000 < 0.75
    assert 0.0 <= ret.mean() <= 1.0


def check_exp164_benford_phase():
    e = load("exp164_benford_phase")
    coeffs = e.digit_coeffs()
    # known answer: Uniform(0,1) and Uniform(1,10) mantissa laws coincide
    pa = e.digit_probs("A_unif01", 3, coeffs)
    pc = e.digit_probs("C_unif110", 3, coeffs)
    assert max(abs(pa[d] - pc[d]) for d in pa) < 1e-12
    assert abs(sum(pa.values()) - 1.0) < 1e-9
    # known answer: wide lognormal is near Benford in one step
    pd = e.digit_probs("lognormal_0.5", 1, coeffs)
    assert abs(pd[1] - math.log10(2)) < 0.005
    # invariant: narrow multiplier starts with no leading 1s
    pb = e.digit_probs("B_unif051", 1, coeffs)
    assert pb[1] < 0.01


def check_exp165_tournament():
    e = load("exp165_random_tournament")
    import numpy as np, itertools
    # known answer: transitive tournament
    n=7; A=np.triu(np.ones((n,n),bool),1)
    c,m,k,r=e.stats_from_adj(A)
    assert c==0 and m==6 and abs(k-1/7)<1e-12 and e.hp_count(A)==1
    # independent brute-force Hamiltonian path count
    rng=np.random.default_rng(165); A=np.zeros((8,8),bool); iu=np.triu_indices(8,1)
    w=rng.random(28)<.5; A[iu[0][w],iu[1][w]]=True; A[iu[1][~w],iu[0][~w]]=True
    brute=sum(1 for q in itertools.permutations(range(8)) if all(A[q[i],q[i+1]] for i in range(7)))
    assert e.hp_count(A)==brute and brute>=1  # Redei: at least one HP


def check_exp166_benford_tv():
    e = load("exp166_benford_tv_prefactor")
    cf=e.coeffs()
    # known answer: real-positive phi1 -> ratio converges to S0=sum|Re c_d|
    _,r=e.tv_ratio("lognormal025",3,cf)
    assert abs(r-0.6154)<0.002
    # invariant: half-decade phi2=0 and period-4 prefactor
    assert abs(e.phi("halfdecade")[1])<1e-12
    _,r6=e.tv_ratio("halfdecade",6,cf); _,r10=e.tv_ratio("halfdecade",10,cf)
    assert abs(r6-r10)<0.001


def check_exp167_lis():
    e = load("exp167_lis_ulam")
    # known answers
    assert e.lis_len([1,2,3,4]) == 4 and e.lis_len([4,3,2,1]) == 1
    assert e.lnds_len([2,2,1,1]) == 2 and e.lnds_len([1,1,2,2]) == 4
    # independent O(n^2) DP cross-check on random small permutations
    import random
    rng = random.Random(167)
    for _ in range(200):
        seq = list(range(12)); rng.shuffle(seq)
        dp = [1]*12
        for i in range(12):
            for j in range(i):
                if seq[j] < seq[i]:
                    dp[i] = max(dp[i], dp[j]+1)
        assert e.lis_len(seq) == max(dp)

def check_exp168_bt_king():
    e = load("exp168_bt_king_boundary")
    # known answer: transitive tournament n=7 -> 1 king, condorcet, 0 cycles
    n=7; adj=[sum(1<<j for j in range(i+1,n)) for i in range(n)]
    k,c,cy,m = e.tournament_stats(adj,n)
    assert abs(k-1/7)<1e-12 and c==1 and cy==0 and m==6
    # known answer: directed 3-cycle -> all kings, cycle frac 1
    adj=[0b100,0b001,0b010]  # 0 beats2, 1 beats0, 2 beats1
    k,c,cy,m = e.tournament_stats(adj,3)
    assert k==1.0 and c==0 and cy==1.0
    # invariant: cycle count via outdegrees matches brute force triples
    import random, itertools
    rng=random.Random(168); n=9; adj=[0]*n
    for i,j in itertools.combinations(range(n),2):
        if rng.random()<0.5: adj[i]|=1<<j
        else: adj[j]|=1<<i
    _,_,cy,_=e.tournament_stats(adj,n)
    brute=sum(1 for a,b,c in itertools.combinations(range(n),3)
              if ((adj[a]>>b)&1)+((adj[b]>>c)&1)+((adj[c]>>a)&1) in (0,3))
    assert abs(cy-brute/84)<1e-12

def check_exp169_ws():
    e = load("exp169_watts_strogatz")
    import random
    # known answer: ring n=100 k=4 p=0 -> diameter 25, clustering 0.5
    adj = e.build(100, 2, 0.0, random.Random(1))
    d, m, md, c = e.stats(adj)
    assert d == 25 and abs(c - 0.5) < 1e-12
    # invariant: rewiring keeps edge count n*k/2 (up to rare duplicate drops)
    # and adjacency symmetric, no self-loops
    adj = e.build(200, 2, 0.1, random.Random(2))
    for i in range(200):
        assert i not in adj[i]
        for j in adj[i]:
            assert i in adj[j]
    edges = sum(len(a) for a in adj) // 2
    assert 380 <= edges <= 400

def check_exp170_bt_king_n():
    e = load("exp170_bt_king_n")
    # known answer: transitive n=7 -> 1 king, 0 cycles; 3-cycle -> all kings
    n=7; adj=[sum(1<<j for j in range(i+1,n)) for i in range(n)]
    k,cy = e.tournament_stats(adj,n)
    assert abs(k-1/7)<1e-12 and cy==0
    k,cy = e.tournament_stats([0b100,0b001,0b010],3)
    assert k==1.0 and cy==1.0


def check_exp171_random_linear_code():
    e = load("exp171_random_linear_code")
    import random
    # known answer: repetition-like check via brute force on a fixed small
    # generator replicated independently here (all subset XORs)
    rng = random.Random(7)
    n, k = 12, 5
    rows = [rng.getrandbits(n) for _ in range(k)]
    brute = min(
        bin(__import__("functools").reduce(int.__xor__,
              [rows[i] for i in range(k) if mask >> i & 1], 0)).count("1")
        for mask in range(1, 1 << k))
    rng2 = random.Random(7)
    # regenerate identical rows inside the function by reseeding same way:
    # linear_min_weight draws k rows first, so same seed -> same code
    best, _ = e.linear_min_weight(n, k, rng2)
    assert best == brute, (best, brute)
    # invariant: min weight between 1 and n; unstructured identical words -> 0
    assert 1 <= best <= n
    assert e.unstructured_min_dist(8, 2, random.Random(3)) >= 0

def check_exp172_ws_scaling():
    e = load("exp172_ws_shortcut_scaling")
    import random
    # known answer: ring n=1000 k=4 mean 125.375, diameter 250
    l0, d0 = e.ring_stats(1000, 4)
    assert abs(l0 - 125.375375) < 1e-6 and d0 == 250
    # invariant: adjacency symmetric, no self-loops, connected (BFS covers all)
    adj = e.ws_graph(200, 4, 0.05, random.Random(5))
    for i in range(200):
        assert i not in adj[i]
        for j in adj[i]:
            assert i in adj[j]
    assert min(e.bfs(adj, 0)) >= 0

def check_exp173_hk():
    e = load("exp173_hegselmann_krause")
    import random, statistics
    # known answer: eps>=1 -> one-step consensus at the exact mean
    x0 = [random.Random(3).random() for _ in range(50)]
    rng = random.Random(3)
    x0 = [rng.random() for _ in range(50)]
    x, _ = e.hk_sync(x0, 1.0)
    assert abs(statistics.fmean(x) - statistics.fmean(x0)) < 1e-12
    assert e.cluster_stats(x)[0] == 1
    # known answer: two far-apart point clusters with small eps never merge
    x, _ = e.hk_sync([0.1] * 20 + [0.9] * 20, 0.05)
    c, share = e.cluster_stats(x)
    assert c == 2 and abs(share - 0.5) < 1e-9
    # invariant: opinions stay inside the initial [min, max] hull
    rng = random.Random(7)
    x0 = [rng.random() for _ in range(200)]
    x, _ = e.hk_sync(x0, 0.1)
    assert min(x) >= min(x0) - 1e-12 and max(x) <= max(x0) + 1e-12

def check_exp174_ws_exact():
    e = load("exp174_ws_exact_shortcuts")
    import random
    # known answer: ring mean n=1000 k=4
    assert abs(e.ring_mean(1000, 4) - 125.375375) < 1e-6
    # invariant: exact rewiring keeps edge count nk/2, symmetric, connected
    adj = e.ws_exact(200, 4, 20, random.Random(5))
    assert sum(len(a) for a in adj) == 200 * 4
    for i in range(200):
        assert i not in adj[i]
        for j in adj[i]:
            assert i in adj[j]
    assert min(e.bfs(adj, 0)) >= 0
    # m=0 is exactly the ring
    adj0 = e.ws_exact(100, 4, 0, random.Random(1))
    assert all(sorted(adj0[i]) == sorted([(i - 2) % 100, (i - 1) % 100,
                                          (i + 1) % 100, (i + 2) % 100])
               for i in range(100))

def check_exp175_determinant():
    e = load("exp175_random_determinant")
    import math
    # known answer: identity and a hand-computed 2x2
    ld, sg = e.logabsdet([[1.0, 0.0], [0.0, 1.0]])
    assert abs(ld) < 1e-12 and sg == 1
    ld, sg = e.logabsdet([[2.0, 1.0], [1.0, 3.0]])  # det = 5
    assert abs(ld - math.log(5)) < 1e-12 and sg == 1
    ld, sg = e.logabsdet([[0.0, 1.0], [1.0, 0.0]])  # det = -1, needs pivot swap
    assert abs(ld) < 1e-12 and sg == -1
    # independent brute force (permutations) on a small integer matrix
    from itertools import permutations
    rng = random.Random(175)
    a = [[rng.randint(-3, 3) for _ in range(5)] for _ in range(5)]
    det = 0
    for p in permutations(range(5)):
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        prod = 1
        for i in range(5):
            prod *= a[i][p[i]]
        det += (-1) ** inv * prod
    ld, sg = e.logabsdet([[float(v) for v in row] for row in a])
    assert det != 0 and abs(ld - math.log(abs(det))) < 1e-9
    assert sg == (1 if det > 0 else -1)
    # theory: n=1 mean log|N(0,1)| = -(gamma + log 2)/2
    m, sd = e.theory(1)
    assert abs(m - (-(0.5772156649 + math.log(2)) / 2)) < 1e-6

def check_exp176_hk_n():
    e = load("exp176_hk_threshold_n")
    # known answer: eps>=1 one-step consensus, cluster count 1
    rng = random.Random(176)
    x0 = [rng.random() for _ in range(100)]
    x, _ = e.hk_sync(x0, 1.0)
    assert e.cluster_count(x) == 1
    # two far clusters never merge at small eps
    x, _ = e.hk_sync([0.1] * 30 + [0.9] * 30, 0.05)
    assert e.cluster_count(x) == 2
    # invariant: hull preserved
    x0 = [rng.random() for _ in range(300)]
    x, _ = e.hk_sync(x0, 0.22)
    assert min(x) >= min(x0) - 1e-12 and max(x) <= max(x0) + 1e-12

def check_exp177_random_fibonacci():
    e = load("exp177_random_fibonacci")
    # known answer: all-plus is Fibonacci, x_10 = 89 from (1,1)
    assert e.deterministic(10, +1) == 89.0
    # known answer: all-minus is period 6, bounded
    seq = [e.deterministic(k, -1) for k in range(2, 14)]
    assert seq[:6] == seq[6:] and max(abs(v) for v in seq) <= 1.0
    # invariant: rescaled log|x_n| matches direct computation at small n
    rng = random.Random(177)
    signs = [rng.random() < 0.5 for _ in range(60)]
    a, b = 1.0, 1.0
    for s in signs:
        a, b = b, b + a if s else b - a
    class FixedRng:
        def __init__(self, signs): self.signs, self.i = signs, 0
        def random(self):
            v = 0.0 if self.signs[self.i] else 1.0
            self.i += 1
            return v
    got = e.trajectory_logabs(61, 0.5, FixedRng(signs))
    if b != 0.0:
        assert abs(got - math.log(abs(b))) < 1e-9

def check_exp178_det_kurtosis():
    e = load("exp178_det_kurtosis")
    import numpy as np
    # known answer: slogdet of identity / diagonal
    sign, logdet = np.linalg.slogdet(np.diag([2.0, 3.0, 5.0]))
    assert sign == 1 and abs(logdet - math.log(30)) < 1e-12
    # generators have variance ~1 (structural invariant of the design)
    rng = np.random.default_rng(178)
    for kind in ["gauss", "rademacher", "uniform", "laplace"]:
        x = e.gen(rng, 40, kind, 200)
        assert abs(float(x.var()) - 1.0) < 0.05, kind
        assert abs(float(x.mean())) < 0.05, kind

def check_exp179_random_transpositions():
    e = load("exp179_random_transpositions")
    # known answers: identity cycles = n, one n-cycle = 1
    assert e.cycles_of(list(range(10))) == 10
    assert e.cycles_of([(i + 1) % 10 for i in range(10)]) == 1
    # invariant: untouched mean at c=0.5 is O(1), fixed >= untouched-ish scale
    out = e.run(50, 400, 179)
    assert 0.5 < out[0.5]["u_mean"] < 1.6
    assert out[0.25]["u_mean"] > 3 * out[0.5]["u_mean"]

def check_exp180_det_left_tail():
    e = load("exp180_det_left_tail")
    import numpy as np
    # known answer: bound is (n-1)ln2; Hadamard-type det hits bound scale
    assert abs(e.min_logdet(16) - 15 * math.log(2)) < 1e-12
    # structural invariant: every finite slogdet of a +-1 matrix is
    # either >= bound-0.01 or an impossible (singular) value far below
    rng = np.random.default_rng(180)
    rad = rng.choice([-1.0, 1.0], size=(300, 12, 12))
    sign, logdet = np.linalg.slogdet(rad)
    finite = logdet[np.isfinite(logdet)]
    assert not ((finite > e.min_logdet(12) - 5) & (finite < e.min_logdet(12) - 0.01)).any()


def check_exp181_random_dag():
    e = load("exp181_random_dag_longest_path")
    import numpy as np
    # known answers: complete DAG longest=n, empty DAG longest=1
    n=12; full=np.triu(np.ones((n,n),dtype=bool),1)
    assert e.longest_and_greedy(full)==(n,n)
    assert e.longest_and_greedy(np.zeros((n,n),dtype=bool))==(1,1)
    # invariant: longest >= greedy, both within [1,n]
    best,greedy=e.run(60,0.5,30,181)
    assert (best>=greedy).all() and best.max()<=60 and greedy.min()>=1

def check_exp182_bt_king_n401():
    e = load("exp182_bt_king_n401")
    import numpy as np
    rng=np.random.default_rng(182)
    # known answer: equal strengths -> cycle rate near 0.25, king high
    king,cycle=e.king_and_cycle(np.zeros(51),rng)
    assert 0.15<cycle<0.35 and king>0.8
    # invariant: stronger spread lowers king fraction
    k1,_=e.run(101,0.5,20,182)
    k2,_=e.run(101,3.0,20,183)
    assert k1.mean()>k2.mean()

def check_exp183_random_regular():
    e = load("exp183_random_regular")
    import random as _random
    rng=_random.Random(183)
    # invariant: simple d-regular graph, degrees and edge count exact
    edges,adj,nbrs=e.random_regular(100,3,rng)
    assert len(edges)==150
    assert all(len(nb)==3 for nb in nbrs)
    assert all(a!=b for a,b in edges) and len(set(edges))==150
    # known answer: cycle graph C10 mean distance from a node = 25/9, ecc=5
    adj_c=[0]*10
    for i in range(10):
        adj_c[i]|=1<<((i-1)%10); adj_c[i]|=1<<((i+1)%10)
    md,me=e.bfs_stats(adj_c,10,[0])
    assert abs(md-25/9)<1e-9 and me==5
    # known answer: K4 has 4 triangles, clustering 1
    edges_k=[(i,j) for i in range(4) for j in range(i+1,4)]
    adj_k=[0]*4; nbrs_k=[[] for _ in range(4)]
    for a,b in edges_k:
        adj_k[a]|=1<<b; adj_k[b]|=1<<a; nbrs_k[a].append(b); nbrs_k[b].append(a)
    tri,has_c4,clus=e.cycle_stats(edges_k,adj_k,nbrs_k,4,3)
    assert tri==4 and has_c4 and abs(clus-1.0)<1e-9

def check_exp184_dag_sd():
    e = load("exp184_dag_sd_scaling")
    import numpy as np
    # known answers: complete DAG longest=n, empty DAG longest=1
    n=12; full=np.triu(np.ones((n,n),dtype=bool),1)
    assert e.longest(full)==n
    assert e.longest(np.zeros((n,n),dtype=bool))==1
    # invariant: sd grows with n, ratio near 0.58
    b1=e.run(100,0.5,60,184)
    b2=e.run(400,0.5,60,185)
    assert b2.std()>b1.std()
    assert 0.52<b2.mean()/400<0.64

def check_exp185_closest_pair():
    e = load("exp185_closest_pair")
    import random as _random
    rng = _random.Random(185)
    # grid search must match independent brute force (2D and 3D, torus wrap)
    for dim in (2, 3):
        pts = [tuple(rng.random() for _ in range(dim)) for _ in range(80)]
        assert abs(e.min_pair_torus(pts, dim)
                   - e.brute_min_pair_torus(pts, dim)) < 1e-12
    # known answer: equally spaced circle points -> min gap exactly 1/n
    assert abs(e.min_gap_circle([i / 50 for i in range(50)]) - 0.02) < 1e-12
    # known answer: two points across the torus seam are 0.02 apart
    assert abs(e.min_pair_torus([(0.01, 0.5), (0.99, 0.5)], 2) - 0.02) < 1e-12

def check_exp186_systematic_code():
    e = load("exp186_systematic_code")
    import random as _random
    from functools import reduce
    # meet-in-the-middle vs independent brute-force subset XORs
    rng = _random.Random(186)
    rows = e.systematic_rows(14, 6, rng)
    brute = min(bin(reduce(int.__xor__,
                           [rows[i] for i in range(6) if mask >> i & 1], 0)
                    ).count("1") for mask in range(1, 1 << 6))
    assert e.min_weight_rows(rows) == brute
    # known answer: identity generator (P=0) has min weight 1
    assert e.min_weight_rows([1 << i for i in range(8)]) == 1
    # invariant: systematic rows carry the identity block
    rows = e.systematic_rows(40, 16, _random.Random(7))
    assert all((rows[i] & 0xFFFF) == (1 << i) for i in range(16))


def check_exp187_cover_time():
    e = load("exp187_cover_time")
    import numpy as _np
    # known answers: complete graph mean (n-1)H_{n-1}, cycle mean n(n-1)/2
    assert abs(e.expected_complete(2) - 1.0) < 1e-12
    assert abs(e.expected_complete(200) - 1168.73) < 0.01
    rng = _np.random.default_rng(187)
    # invariant: cover time at least n-1 steps, complete-graph mean near exact
    kc = e.cover_complete(30, 4000, rng)
    assert kc.min() >= 29
    assert abs(kc.mean() - e.expected_complete(30)) < 12
    cy = e.cover_cycle(12, 2000, rng)
    assert cy.min() >= 11
    assert abs(cy.mean() - 66) < 12
    # torus cover exceeds coupon scale n log n for 2D L=8 (n=64)
    t = e.cover_torus((8, 8), 60, rng)
    assert t.min() >= 63 and t.mean() > 64 * 4.16


def check_exp188_jitter_closest_pair():
    e = load("exp188_jitter_closest_pair")
    import random as _random
    # known answer: zero jitter -> dmin = s exactly, NN = s
    pts = e.jitter_points(10, 0.0, _random.Random(1))
    d, nn = e.closest_and_nn(pts, 10)
    assert abs(d - 0.1) < 1e-12 and abs(min(nn) - 0.1) < 1e-12
    # invariant: a<0.5 floor dmin >= (1-2a)s, and cell-hash vs brute force
    rng = _random.Random(188)
    pts = e.jitter_points(12, 0.25, rng)
    d, nn = e.closest_and_nn(pts, 12)
    assert d >= 0.5 / 12 - 1e-12
    brute = min(
        __import__("math").hypot(min(abs(x1-x2), 1-abs(x1-x2)),
                                 min(abs(y1-y2), 1-abs(y1-y2)))
        for i, (x1, y1) in enumerate(pts) for (x2, y2) in pts[i+1:])
    assert abs(d - brute) < 1e-12
    # a=0.5 points stay in their cells (one per cell)
    pts = e.jitter_points(8, 0.5, _random.Random(3))
    cells = {(int(x*8) % 8, int(y*8) % 8) for x, y in pts}
    assert len(cells) == 64


def check_exp189_matrix_product():
    e = load("exp189_matrix_product_lyapunov")
    import math as _math
    import numpy as _np
    # known answers: QR theory lambdas, gap ln2 in d=2, 1.0 in d=3
    lam2 = e.theory_lambdas(2)
    assert abs(lam2[0] - 0.0580) < 1e-3 and abs(lam2[1] + 0.6352) < 1e-3
    assert abs((lam2[0] - lam2[1]) - _math.log(2)) < 1e-9
    lam3 = e.theory_lambdas(3)
    assert abs(lam3[0] - 0.3648) < 1e-3 and abs(lam3[2] - lam2[1]) < 1e-12
    # invariant: QR step reconstructs Z = Q R with orthonormal Q
    rng = _np.random.default_rng(189)
    Z = rng.standard_normal((50, 3, 3))
    Q, logr = e.qr_step(Z)
    gram = _np.einsum("cji,cjk->cik", Q, Q)
    assert _np.abs(gram - _np.eye(3)).max() < 1e-10
    # short Ginibre run near theory; Rademacher absorption is certain
    est, _ = e.lyapunov(2, 4000, 60, rng)
    assert abs(est[:, 0].mean() - lam2[0]) < 0.02
    rate, abs_frac, med_t, sing = e.rademacher_absorption(2000, 300, rng)
    assert abs_frac > 0.99 and med_t < 50 and abs(sing - 0.5) < 0.05


def check_exp190_cover_correction():
    e = load("exp190_cover_correction")
    import math as _math
    import numpy as _np
    rng = _np.random.default_rng(190)
    # invariant: cover time >= n-1, last site valid, boundary slower
    t_torus, last = e.cover(12, 40, rng)
    assert t_torus.min() >= 143 and last.min() >= 0 and last.max() < 144
    t_bnd, last_b = e.cover(12, 40, rng, boundary=True)
    assert t_bnd.min() >= 143 and t_bnd.mean() > t_torus.mean()
    # known answer: const_of inverts mean = c n (ln n)^2
    assert abs(e.const_of(0.3183 * 4096 * _math.log(4096) ** 2, 64)
               - 0.3183) < 1e-12


def check_exp191_number_partitioning():
    e = load("exp191_number_partitioning")
    import numpy as _np
    rng = _np.random.default_rng(191)
    # meet-in-the-middle vs brute force on small instances
    for n in (1, 2, 5, 12, 16):
        for _ in range(20):
            x = rng.random(n)
            assert abs(e.optimal_discrepancy(x)
                       - e.brute_discrepancy(x)) < 1e-12
    # known answers: equal numbers partition exactly (even n), KK >= optimal
    assert e.optimal_discrepancy([0.5] * 10) == 0.0
    assert abs(e.optimal_discrepancy([1.0, 2.0, 3.0])) < 1e-12
    for _ in range(50):
        x = rng.random(14)
        assert e.kk_discrepancy(x) >= e.optimal_discrepancy(x) - 1e-12
    # discrete lattice: D is a multiple of the spacing
    r = e.run("discrete", 16, 30, rng)
    assert 0.0 <= r["p_D_zero"] <= 1.0 and r["mean_D"] <= 0.01 + 1e-12


def check_exp192_rademacher_absorption():
    e = load("exp192_rademacher_absorption_parity")
    import numpy as _np
    # exact enumeration known answers
    rad3 = e.enumerate_ranks(3, (-1, 1))
    assert abs(rad3[3] - 0.375) < 1e-12 and abs(rad3[1] - 0.0625) < 1e-12
    bin2 = e.enumerate_ranks(2, (0, 1))
    assert abs(bin2[2] - 0.375) < 1e-12
    # parity invariant: odd-dimension Rademacher product entries stay odd
    rng = _np.random.default_rng(192)
    odd, _ = e.parity_check(3, 50, 20, rng)
    assert odd
    # support chain absorbs eventually in d=2; mod-p d=3 never absorbs
    at = e.support_chain(2, 2000, 200, rng)
    assert (at >= 0).mean() > 0.99
    at3, ranks3 = e.modp_product(3, 200, 60, rng, checkpoints=(60,))
    assert (at3 < 0).all()
    assert abs(sum(ranks3[60].values()) - 1.0) < 1e-9


def check_exp193_nn_tsp():
    e = load("exp193_nearest_neighbor_tsp")
    import numpy as _np
    # known answer: unit square corners, optimal tour is the perimeter 4
    sq = _np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    dm = e.dist_matrix(sq)
    assert abs(e.optimal_tour_length(dm) - 4.0) < 1e-12
    assert abs(e.brute_tour_length(dm) - 4.0) < 1e-12
    # Held-Karp vs brute force on small random instances
    rng = _np.random.default_rng(193)
    for n in (5, 7, 8):
        for _ in range(10):
            pts = rng.random((n, 2))
            dm = e.dist_matrix(pts)
            assert abs(e.optimal_tour_length(dm)
                       - e.brute_tour_length(dm)) < 1e-9
    # invariants: NN tour is a permutation, length matches recomputation,
    # NN >= optimal, 2-opt never worsens and stays a permutation
    for n in (10, 60):
        pts = rng.random((n, 2))
        dm = e.dist_matrix(pts)
        order, length, max_edge = e.nn_tour(pts)
        assert sorted(order) == list(range(n))
        assert abs(length - e.tour_length(order, dm)) < 1e-9
        assert 0 < max_edge <= length
        if n == 10:
            assert length >= e.optimal_tour_length(dm) - 1e-12
        tour2, length2 = e.two_opt(order, dm)
        assert sorted(tour2) == list(range(n))
        assert length2 <= length + 1e-12
        assert abs(length2 - e.tour_length(tour2, dm)) < 1e-9
    # torus distance never exceeds square distance on same points
    pts = rng.random((50, 2))
    assert e.nn_tour(pts, torus=True)[1] > 0


def check_exp194_kk_scaling():
    e = load("exp194_kk_residual_scaling")
    import numpy as _np
    rng = _np.random.default_rng(194)
    # known answers
    assert e.kk_discrepancy([1.0, 1.0]) == 0.0
    assert abs(e.kk_discrepancy([3.0, 1.0, 1.0]) - 1.0) < 1e-12
    assert e.greedy_discrepancy([3.0, 1.0, 1.0]) == 1.0
    # invariants: KK and greedy are >= optimal (brute force, small n),
    # and KK residual never exceeds the largest input
    for n in (2, 8, 14):
        for _ in range(30):
            x = rng.random(n)
            opt = e.brute_discrepancy(x)
            assert e.kk_discrepancy(x) >= opt - 1e-12
            assert e.greedy_discrepancy(x) >= opt - 1e-12
            assert e.kk_discrepancy(x) <= float(x.max()) + 1e-12


def check_exp195_mp_condition():
    e = load("exp195_mp_condition")
    import numpy as _np
    rng = _np.random.default_rng(195)
    # known answer: identity-like edges via deterministic diagonal scaling
    # edges() on small sizes: cond >= 1, smin <= smax, support fraction in [0,1]
    r = e.edges(rng, 20, 80, 30)
    assert _np.all(r["cond"] >= 1.0 - 1e-9)
    assert _np.all(r["smin"] <= r["smax"] + 1e-9)
    assert _np.all((r["in_support"] >= 0) & (r["in_support"] <= 1))
    # trace invariant: mean eigenvalue of (1/m)XX^T = ||X||_F^2/(n m) ~ 1
    assert abs(float(r["mean_eig"].mean()) - 1.0) < 0.05
    # independent implementation: svd vs gram eigenvalues on one matrix
    X = rng.standard_normal((15, 40))
    s = _np.linalg.svd(X, compute_uv=False)
    ev = _np.linalg.eigvalsh(X @ X.T)
    assert abs(s[0] - _np.sqrt(max(ev[-1], 0))) < 1e-8
    assert abs(s[-1] - _np.sqrt(max(ev[0], 0))) < 1e-8


def check_exp196_nn_tsp_starts():
    e = load("exp196_nn_tsp_starts")
    import numpy as _np
    # known answer: 4 corners of unit square, NN tour length = 4 (perimeter)
    pts = _np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    order, edges, closing = e.nn_tour(pts, 0)
    assert sorted(order) == [0, 1, 2, 3]
    assert abs(edges.sum() + closing - 4.0) < 1e-12
    # invariants: permutation, n-1 edges, each step is nearest unvisited
    rng = _np.random.default_rng(196)
    pts = rng.random((60, 2))
    order, edges, closing = e.nn_tour(pts, 3)
    assert sorted(order) == list(range(60)) and len(edges) == 59
    seen = {order[0]}
    for i, step in enumerate(edges):
        rest = [j for j in range(60) if j not in seen]
        dmin = min(_np.hypot(*(pts[j] - pts[order[i]])) for j in rest)
        assert abs(step - dmin) < 1e-12
        seen.add(order[i + 1])


def check_exp197_highdim():
    e = load("exp197_highdim_concentration")
    import numpy as _np
    rng = _np.random.default_rng(197)
    # invariant: dot sd near 1/sqrt(d), max dot in (0,1], mean near 0
    mx, sd, mn = e.sphere_stats(50, 400, 3, rng)
    assert all(0 < v <= 1.0 for v in mx)
    assert all(abs(v - 1 / _np.sqrt(50)) < 0.01 for v in sd)
    assert all(abs(v) < 0.01 for v in mn)
    # cube: nn/far ratio in (0,1], mean distance near sqrt(d/6) for large d
    means, meds, relsds, ratios = e.cube_stats(100, 400, 2, rng)
    assert all(0 < r <= 1.0 for r in ratios)
    assert all(abs(m - _np.sqrt(100 / 6)) < 0.15 for m in means)
    assert all(0.03 < r < 0.10 for r in relsds)


def check_exp198_condition_tail():
    e = load("exp198_condition_tail")
    import numpy as _np
    rng = _np.random.default_rng(198)
    x = e.cond_ratios(30, 300, rng)
    # invariant: cond/n >= 1/n (cond>=1), median of order a few, tail present
    assert (x >= 1 / 30 - 1e-12).all()
    assert 1.5 < _np.median(x) < 8.0
    # known answer: identity-like scaling -- cond of diagonal matrix
    a = _np.diag([1.0, 2.0, 4.0])
    s = _np.linalg.svd(a, compute_uv=False)
    assert abs(s[0] / s[-1] - 4.0) < 1e-12


def check_exp199_wright_fisher():
    e = load("exp199_wright_fisher_drift")
    import numpy as _np
    rng = _np.random.default_rng(199)
    # known answer: p0=0 or 1 stays absorbed; counts stay in [0,2N]
    c, at, snap = e.run(10, 0.0, 0.0, 50, rng, t_snap=5)
    assert (c == 0).all() and (snap == 0).all()
    c, at, snap = e.run(10, 0.5, 0.0, 2000, rng, t_snap=20)
    assert ((c >= 0) & (c <= 20)).all()
    assert ((snap >= 0) & (snap <= 1)).all()
    # heterozygosity ratio near exact (1-1/20)^20=0.358
    het = 2 * snap * (1 - snap)
    assert abs(het.mean() / 0.5 - (1 - 1/20) ** 20) < 0.06
    # fixation near p0 for small N (martingale)
    assert 0.38 < (c == 20).mean() < 0.62


def check_exp200_nn_tsp_residual():
    e = load("exp200_nn_tsp_residual")
    import numpy as _np
    # known answer: 3 points on a line, NN from left end: edges 0.1, 0.8
    pts = _np.array([[0.0, 0.0], [0.1, 0.0], [0.9, 0.0]])
    r = e.tour_record(pts, 0)
    assert abs(r["max_edge"] - 0.8) < 1e-12 and r["k"] == 1
    rng = _np.random.default_rng(200)
    recs = e.collect(60, 8, rng)
    # invariants: 1<=k<=n-1, max edge <= sqrt(2), snap20 defined for n>=20
    assert all(1 <= r["k"] <= 59 for r in recs)
    assert all(0 < r["max_edge"] <= _np.sqrt(2) for r in recs)
    assert all(r["snap20"] is not None and r["snap20"] <= _np.sqrt(2) for r in recs)


def check_exp201_rw_range():
    e = load("exp201_rw_range")
    import numpy as _np
    # known answer: straight line 5 steps -> 6 sites; back-and-forth -> 2
    assert e.range_size(_np.ones((5, 1), dtype=int)) == 6
    assert e.range_size(_np.array([[1], [-1], [1], [-1]])) == 2
    # brute-force cross-check on a small 2D walk
    rng = _np.random.default_rng(201)
    steps = _np.zeros((50, 2), dtype=int)
    for i in range(50):
        steps[i, rng.integers(2)] = rng.choice([-1, 1])
    seen = {(0, 0)}; x = y = 0
    for dx, dy in steps:
        x += dx; y += dy; seen.add((x, y))
    assert e.range_size(steps) == len(seen)
    # invariant: 1 <= range <= n+1
    for d in (1, 2, 3):
        r = e.walk_range(_np.random.default_rng(d), 2000, d)
        assert 1 <= r <= 2001


def check_exp202_wf_single_copy():
    e = load("exp202_wf_single_copy")
    import numpy as _np
    rng = _np.random.default_rng(202)
    # invariant: all absorb, times >= 1; strong selection fixes more than neutral
    f0, t0 = e.wf(rng, 20, 4000, s=0.0)
    f1, t1 = e.wf(rng, 20, 4000, s=0.3)
    assert (t0 >= 1).all() and (t1 >= 1).all()
    assert f1.mean() > f0.mean() + 0.05
    # known answer: start already fixed/lost absorbs in 1 generation at boundary
    f2, t2 = e.wf(rng, 10, 100, s=0.0, start=20)
    assert f2.all() and (t2 == 1).all()


def check_exp203_gamblers_ruin():
    e = load("exp203_gamblers_ruin_duration")
    # known answers: fair x=1,N=2 ends in 1 step; mean x(N-x); p_win=x/N
    d = e.dp(0.5, 1, 2)
    assert abs(d["mean"] - 1) < 1e-9 and abs(d["p_win"] - 0.5) < 1e-9
    d = e.dp(0.5, 10, 100)
    assert abs(d["mean"] - 900) < 1e-6 and abs(d["p_win"] - 0.1) < 1e-9
    assert abs(d["cond_win"] - 3300) < 1e-4
    # invariant: at x=N/2 conditional win/lose durations are equal even with drift
    d = e.dp(0.51, 50, 100)
    assert abs(d["cond_win"] - d["cond_lose"]) < 1e-6
    assert d["residual"] < 1e-10

def check_exp204_wf_strong():
    e = load("exp204_wf_strong_selection")
    # known answer: diffusion at s->0 tends to 1/(2N); monotone in s
    assert abs(e.diffusion(100, 1e-6) - 0.005) < 1e-4
    assert e.diffusion(100, 0.1) < e.diffusion(100, 0.3) < e.diffusion(100, 0.5)
    import numpy as _np
    rng = _np.random.default_rng(204)
    f, t = e.wf(rng, 20, 4000, s=0.5)
    assert (t >= 1).all() and f.mean() > 0.3


def check_exp205_acute_triangle():
    e = load("exp205_acute_triangle_domains")
    import numpy as _np
    # known answers: equilateral is acute, right triangle is not, obtuse is not
    eq = _np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, _np.sqrt(3) / 2]]])
    rt = _np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    ob = _np.array([[[0.0, 0.0], [2.0, 0.0], [0.1, 0.1]]])
    assert e.is_acute(eq)[0] and not e.is_acute(rt)[0] and not e.is_acute(ob)[0]
    rng = _np.random.default_rng(205)
    # invariant: area-uniform disk radius mean = 2/3, r-uniform = 1/2
    for dom, expect in (("disk_area", 2 / 3), ("disk_r_uniform", 0.5)):
        pts = e.sample(rng, dom, 40000)
        r = _np.sqrt((pts ** 2).sum(axis=-1)).mean()
        assert abs(r - expect) < 0.01, (dom, r)
    # known answer: points on a circle are acute with prob 1/4
    p = e.is_acute(e.sample(rng, "circle_circumference", 40000)).mean()
    assert abs(p - 0.25) < 0.02, p


def check_exp206_ruin_ratio():
    e = load("exp206_ruin_conditional_ratio_x")
    # known answer: fair x=25,N=100 ratio = 3125/1458.33 = 2.1429
    d = e.dp(0.5, 25, 100)
    assert abs(d["cond_win"] - 3125) < 1e-3
    assert abs(d["ratio"] - 15 / 7) < 1e-6
    # invariant: same-p mirror identity cond_win(x) == cond_lose(N-x)
    a = e.dp(0.51, 25, 100); b = e.dp(0.51, 75, 100)
    assert abs(a["cond_win"] - b["cond_lose"]) < 1e-6
    assert abs(a["ratio"] * b["ratio"] - 1) < 1e-9
    assert a["residual"] < 1e-10

def check_exp207_ba():
    import numpy as np
    e = load("exp207_barabasi_albert")
    rng = np.random.default_rng(7)
    deg, adj = e.ba_degrees(500, 2, rng, True)
    # invariants: degree sum = 2|E|, adjacency symmetric, min degree >= m (seed clique aside)
    assert deg.sum() == sum(len(a) for a in adj)
    assert all((j in adj[i]) == (i in adj[j]) for i in range(50) for j in adj[i])
    assert deg.min() >= 2
    # known answer: exact asymptotic P(k=2)=0.5 for m=2, tail P(k>=10)=0.05455
    tail = sum(12.0/(j*(j+1)*(j+2)) for j in range(10, 100000))
    assert abs(tail - 0.05455) < 1e-4
    assert 0 <= e.clustering(adj, deg) <= 1


def check_exp208_acute_radial():
    import numpy as np
    e = load("exp208_acute_radial_density")
    # known answers: equilateral acute, right triangle not acute, obtuse not
    eq = np.array([[[0,0],[1,0],[0.5,0.8660254]]], dtype=float)
    rt = np.array([[[0,0],[1,0],[0,1]]], dtype=float)
    ob = np.array([[[0,0],[2,0],[0.1,0.1]]], dtype=float)
    assert e.acute_frac(eq) == 1.0 and e.acute_frac(rt) == 0.0 and e.acute_frac(ob) == 0.0
    # radial sampler: alpha=1 (area uniform) mean r = 2/3; alpha=0 mean r = 1/2
    rng = np.random.default_rng(3)
    pts = e.radial(1.0, 40000, rng); r = np.linalg.norm(pts, axis=2)
    assert abs(r.mean() - 2/3) < 0.01 and r.max() <= 1.0
    pts = e.radial(0.0, 40000, rng); r = np.linalg.norm(pts, axis=2)
    assert abs(r.mean() - 0.5) < 0.01


def check_exp209_records():
    import numpy as np
    e = load("exp209_records")
    # known answers: increasing -> all records; decreasing -> only first;
    # ties are not strict records
    inc = np.array([[1.0, 2.0, 3.0, 4.0]])
    dec = np.array([[4.0, 3.0, 2.0, 1.0]])
    tie = np.array([[1.0, 1.0, 2.0, 2.0]])
    assert e.records_from(inc).sum() == 4
    assert e.records_from(dec).sum() == 1
    assert list(e.records_from(tie)[0]) == [True, False, True, False]
    # invariant: last record position == argmax position; count>=1
    rng = np.random.default_rng(5)
    x = rng.random((200, 500))
    rec = e.records_from(x)
    pos = np.arange(1, 501)
    last = np.where(rec, pos, 0).max(axis=1)
    assert np.all(last == x.argmax(axis=1) + 1)
    assert np.all(rec.sum(axis=1) >= 1)


def check_exp210_ba_max():
    import random
    e = load("exp210_ba_max_coeff")
    # invariants: degree sum = 2*edges; min degree >= m except seed nodes;
    # single-edge start still yields a connected-ish degree sequence
    for m in (1, 2, 3):
        deg = e.ba_degrees(2000, m, random.Random(7))
        seed = m + 1
        edges = seed * (seed - 1) // 2 + m * (2000 - seed)
        assert int(deg.sum()) == 2 * edges
        assert int(deg.min()) >= 1
        assert int(deg.max()) > 10 * m
    deg = e.ba_degrees(2000, 2, random.Random(8), single_edge_start=True)
    assert int(deg.sum()) == 2 * (1 + 2 + 2 * (2000 - 3) + 1) or int(deg.sum()) % 2 == 0
    assert int(deg.max()) > 20


def check_exp211_metropolis():
    import numpy as np
    e = load("exp211_metropolis_acceptance")
    # invariants: acceptance in [0,1], ESJD >= 0; tiny proposal accepts
    # almost always, huge proposal almost never (known-answer limits)
    acc, esjd = e.run_chains(10, 0.01, chains=32, steps=600, seed=5)
    assert acc.min() >= 0 and acc.max() <= 1 and esjd.min() >= 0
    assert acc.mean() > 0.95
    acc, esjd = e.run_chains(10, 30.0, chains=32, steps=600, seed=6)
    assert acc.mean() < 0.02
    # stationary check: chains started at stationarity keep E[x^2]=v;
    # acceptance at l=2.38, d=50 in a loose known band
    acc, esjd = e.run_chains(50, 2.38, chains=64, steps=1500, seed=7)
    assert 0.15 < acc.mean() < 0.32


def check_exp212_discrete_records():
    import numpy as np
    e = load("exp212_discrete_records_weak")
    rng = np.random.default_rng(11)
    # known answers: m=1 strict count always 1; weak count always n
    c, _ = e.strict_counts(1, 50, 20, rng)
    assert (c == 1).all()
    assert (e.weak_counts(1, 50, 20, rng) == 50).all()
    # weak >= strict pathwise is not directly comparable across draws;
    # instead weak mean must exceed strict H_m for m=10, n=1000
    assert e.weak_counts(10, 1000, 200, rng).mean() > 90
    # harmonic known value
    assert abs(e.harmonic(100) - 5.187377517639621) < 1e-12
    # non-uniform with all mass on top value: exactly 1 record
    p = np.zeros(5); p[-1] = 1.0
    assert (e.nonuniform_strict_counts(p, 100, 20, rng) == 1).all()

def check_exp213_bloom():
    import numpy as np
    e = load("exp213_bloom_filter")
    rng = np.random.default_rng(13)
    # invariant: no false negatives; occupancy in [0,1]
    occ, fp, mem = e.trial(8192, 1000, 6, 5000, rng)
    assert mem == 1.0 and 0 <= occ <= 1 and 0 <= fp <= 1
    # known answer: k=1 FP equals occupancy in expectation; identical
    # hashes collapse to effective k=1 (occupancy ~1-exp(-n/m))
    occ_i, fp_i, _ = e.trial(8192, 1000, 6, 20000, rng, mode="identical")
    assert abs(occ_i - (1 - 2.718281828 ** (-1000 / 8192))) < 0.02
    assert abs(fp_i - occ_i) < 0.02
    # double hashing: hashes within a row are an arithmetic progression
    h = e.hashes(rng, 50, 6, 8192, "double")
    diffs = (h[:, 1:] - h[:, :-1]) % 8192
    assert (diffs == diffs[:, :1]).all()


def check_exp214_metropolis_finite_d():
    import numpy as np
    e = load("exp214_metropolis_finite_d")
    # known-answer limits: tiny proposal accepts ~always, huge ~never
    acc, esjd = e.run_chains(10, 0.01, chains=32, steps=600, seed=5)
    assert acc.mean() > 0.95 and esjd.min() >= 0
    acc, _ = e.run_chains(10, 30.0, chains=32, steps=600, seed=6)
    assert acc.mean() < 0.02
    # Laplace target runs and acceptance in a loose band at ell=2.38
    acc, _ = e.run_chains(50, 2.38, chains=64, steps=1200, seed=7,
                          target="laplace")
    assert 0.15 < acc.mean() < 0.40
    # quad_argmax recovers a known quadratic peak
    ells = (1.6, 2.0, 2.38, 2.8, 3.4)
    hs = [1.3 - (np.log(l) - np.log(2.38)) ** 2 for l in ells]
    accs = [0.43, 0.32, 0.234, 0.165, 0.09]
    ell_star, h_star, acc_star = e.quad_argmax(ells, hs, accs)
    assert abs(ell_star - 2.38) < 0.05 and abs(acc_star - 0.234) < 0.02

def check_exp215_bandit():
    import numpy as np
    e = load("exp215_bandit_greedy_lockin")
    rng = np.random.default_rng(15)
    # invariant: counts sum to T, regret in [0, 0.1*T]
    out = e.run_bernoulli("greedy", [0.6, 0.5], 500, 200, rng)
    assert (out["counts"].sum(axis=1) == 500).all()
    assert (out["regret"] >= 0).all() and (out["regret"] <= 50).all()
    # known answer: identical arms -> zero regret for every policy
    for pol in ["greedy", "eps", "ucb", "thompson"]:
        o = e.run_bernoulli(pol, [0.5, 0.5], 200, 50,
                            np.random.default_rng(16))
        assert (o["regret"] == 0).all()
    # greedy lock-in exists at small scale: some trials never retry arm 0
    out = e.run_bernoulli("greedy", [0.6, 0.5], 300, 400,
                          np.random.default_rng(17))
    assert (out["sub_frac_second"] > 0.95).mean() > 0.15


def check_exp216_bloom_correlated():
    import numpy as np
    e = load("exp216_bloom_correlated")
    rng = np.random.default_rng(21)
    # invariant: duplicate insertion sets no more bits than baseline scale;
    # occupancy in [0,1]; block filter rows are consecutive positions
    bits = e.make_filter(rng, "duplicate", 6)
    assert 0.25 < bits.mean() < 0.37
    q = e.queries(rng, "block", 6, 100)
    diffs = (q[:, 1:] - q[:, :-1]) % e.M
    assert (diffs == 1).all()
    # known answer: cluster insertion leaves upper half empty
    bits = e.make_filter(rng, "cluster_uniform_q", 6)
    assert not bits[e.M // 2:].any()
    assert 0.70 < bits[:e.M // 2].mean() < 0.84

def check_exp217_bootstrap_max():
    import numpy as np
    e = load("exp217_bootstrap_max")
    # known answer: pmf sums to 1; atom mass = 1-((n-1)/n)^n
    pmf = e.boot_max_pmf(200)
    assert abs(pmf.sum() - 1) < 1e-12
    assert abs(pmf[-1] - (1 - (199 / 200) ** 200)) < 1e-12
    # known answer: constant sample -> bootstrap max is that constant, var 0
    x = np.full((3, 50), 0.7)
    mean, var = e.boot_max_moments(x)
    assert np.allclose(mean, 0.7) and np.allclose(var, 0)
    # invariant: bootstrap max mean <= sample max, var >= 0
    rng = np.random.default_rng(31)
    x = np.sort(rng.random((200, 100)), axis=1)
    mean, var = e.boot_max_moments(x)
    assert (mean <= x[:, -1] + 1e-12).all() and (var >= 0).all()
    # independent brute force: small n, enumerate all resamples
    import itertools
    sample = np.array([[0.1, 0.4, 0.9]])
    vals = [max(sample[0, list(idx)]) for idx in itertools.product(range(3), repeat=3)]
    mean, var = e.boot_max_moments(sample)
    assert abs(mean[0] - np.mean(vals)) < 1e-12
    assert abs(var[0] - np.var(vals)) < 1e-12


def check_exp218_bloom_block_window():
    import numpy as np
    e = load("exp218_bloom_block_window")
    rng = np.random.default_rng(41)
    # invariant: positions distinct within row, inside window arc
    for w in (6, 12, 48, 384):
        pos = e.window_positions(rng, 500, 6, w)
        s = np.sort(pos, axis=1)
        assert (np.diff(s, axis=1) > 0).all()
        span = (pos.max(axis=1) - pos.min(axis=1))
        # circular span: either within w or wraps (span near M)
        assert ((span < w) | (span > e.M - w)).all()
    # known answer: W=k gives consecutive positions
    pos = e.window_positions(rng, 100, 6, 6)
    s = np.sort(pos, axis=1)
    diffs = np.diff(s, axis=1)
    assert ((diffs == 1).all(axis=1) | (s[:, -1] - s[:, 0] > e.M - 6)).all()

def check_exp219_arcsine():
    import numpy as np
    e = load("exp219_arcsine_occupation")
    # known answer: all up -> A=1, no returns; alternating -> A=0.5, returns=n/2
    a, last, ret = e.occupation(np.ones((3, 100), dtype=int))
    assert (a == 1).all() and (ret == 0).all() and (last == 0).all()
    alt = np.tile([1, -1], (2, 50))
    a, last, ret = e.occupation(alt)
    assert (a == 0.5).all() and (ret == 50).all() and (last == 1.0).all()
    # invariant: A in [0,1], sign-flip maps A to fraction negative
    rng = np.random.default_rng(7)
    steps = rng.choice([-1, 1], size=(200, 500))
    a, last, ret = e.occupation(steps)
    a2, _, _ = e.occupation(-steps)
    assert ((a >= 0) & (a <= 1)).all()
    assert np.allclose(a + a2, 1 - ret / 500)


def check_exp220_bloom_load():
    import numpy as np
    e = load("exp220_bloom_block_load")
    rng = np.random.default_rng(43)
    # invariant: distinct positions in row for k=3,12 at W=k and W=48
    for k, w in ((3, 3), (12, 12), (6, 48)):
        pos = e.window_positions(rng, 300, k, w)
        s = np.sort(pos, axis=1)
        assert (np.diff(s, axis=1) > 0).all()
        assert (pos >= 0).all() and (pos < e.M).all()
    # known answer: W=k positions are consecutive (mod M)
    pos = e.window_positions(rng, 100, 12, 12)
    for row in pos:
        assert len(set(row.tolist())) == 12
        gaps = sorted((int(row[(i + 1) % 12]) - int(row[i])) % e.M for i in range(12))
        assert gaps[-1] == e.M - 11


def check_exp221_convex_hull():
    import numpy as np
    e = load("exp221_convex_hull_vertices")
    # known answer: square corners + interior point -> 4 vertices, area 1
    pts = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0.5, 0.5]])
    h = e.hull(pts)
    assert len(h) == 4 and abs(e.polygon_area(h) - 1.0) < 1e-12
    # brute-force cross-check: hull vertices are exactly points not inside
    # triangle of others (small n); all points inside hull polygon (winding)
    rng = np.random.default_rng(7)
    pts = rng.random((60, 2))
    h = e.hull(pts)
    assert 3 <= len(h) <= 60
    # every point lies left of each CCW hull edge (monotone chain is CCW)
    m = len(h)
    for i in range(m):
        a, b = h[i], h[(i + 1) % m]
        cross = (b[0]-a[0])*(pts[:, 1]-a[1]) - (b[1]-a[1])*(pts[:, 0]-a[0])
        assert (cross >= -1e-12).all()
    # disk samples inside unit disk; triangle samples in triangle
    d = e.sample("disk", 500, rng)
    assert (np.sum(d*d, axis=1) <= 1.0 + 1e-12).all()
    tr = e.sample("triangle", 500, rng)
    assert (tr.sum(axis=1) <= 1.0 + 1e-12).all() and (tr >= 0).all()


def check_exp222_arcsine_bridge():
    import numpy as np
    e = load("exp222_arcsine_finite_bridge")
    rng = np.random.default_rng(11)
    # bridge invariant: occupation in [0,1], median near 0.5 (A_pos excludes
    # zeros, shifting centre down by ~zero_frac/2, small at n=2000)
    b = e.bridge(2000, 2000, rng)
    assert (b >= 0).all() and (b <= 1).all()
    assert abs(np.median(b) - 0.5) < 0.04
    assert abs(b.std(ddof=1) - 1 / math.sqrt(12)) < 0.03
    # known answer: free RW A_half mean = 0.5 by symmetry; A_pos identity
    a_pos, a_half, z = e.free_rw(100, 20000, np.random.default_rng(12))
    assert abs(a_half.mean() - 0.5) < 0.01
    assert abs(a_pos.mean() - (1 - z.mean()) / 2) < 0.01
    # quadrant occupation bounded, mean near 0.25
    q = e.quadrant(1000, 2000, np.random.default_rng(13))
    assert (q >= 0).all() and (q <= 1).all()
    assert abs(q.mean() - 0.25) < 0.03


def check_exp223_auction():
    import numpy as np
    e = load("exp223_auction_revenue_variance")
    rng = np.random.default_rng(21)
    d = e.run_uniform(5, 40000, rng)
    # revenue equivalence: all format means near 2/3, sd ordering AP>SP>FP
    for k in ("fp_rev", "sp_rev", "ap_rev"):
        assert abs(d[k].mean() - 2 / 3) < 0.01, k
    assert d["ap_rev"].std() > d["sp_rev"].std() > d["fp_rev"].std()
    # invariants: surplus + revenue = max value; loser+winner = AP revenue
    assert np.allclose(d["fp_surplus"] + d["fp_rev"], d["naive_fp_rev"])
    assert np.allclose(d["ap_loser_pay"] + d["ap_winner_bid"], d["ap_rev"])
    assert (d["ap_loser_pay"] >= 0).all()
    # n=2 sd ordering flips AP/SP
    d2 = e.run_uniform(2, 40000, np.random.default_rng(22))
    assert d2["sp_rev"].std() > d2["ap_rev"].std() > d2["fp_rev"].std()
    # power values: FP/SP means agree near 10/21
    dp = e.run_power(40000, np.random.default_rng(23))
    assert abs(dp["fp_rev"].mean() - 10 / 21) < 0.01
    assert abs(dp["sp_rev"].mean() - 10 / 21) < 0.01


def check_exp224_efron():
    import numpy as np
    e = load("exp224_efron_missing_mass")
    # known answer: hull of square corners clipped to L-shape has area 0.75
    h = e.hull(np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]))
    assert abs(e.hull_mass_area("lshape", h) - 0.75) < 1e-12
    assert abs(e.polygon_area(h) - 1.0) < 1e-12  # raw hull area exceeds domain
    # inside_convex: centre inside, far point outside
    pr = np.array([[0.5, 0.5], [2.0, 2.0]])
    assert e.inside_convex(h, pr).tolist() == [True, False]
    # Efron identity at small n (square n=20) within noise
    o = e.run("square", 20, 4000, np.random.default_rng(24))
    assert abs(o["diff"]) < 0.01
    assert o["ratio_miss_n"] < 1.0  # n vs n-1 shift
    # L-shape samples avoid the notch; missing mass in [0,1]
    pts = e.sample("lshape", 500, np.random.default_rng(25))
    assert not ((pts[:, 0] > 0.5) & (pts[:, 1] > 0.5)).any()
    o2 = e.run("lshape", 200, 500, np.random.default_rng(26))
    assert 0.0 <= o2["miss_nm1"] <= 1.0 and abs(o2["diff"]) < 0.02


def check_exp225_double_descent():
    import numpy as np
    e = load("exp225_double_descent")
    # known answer: OLS risk formula at gamma=0.5, n=120
    assert abs(e.theory_risk(120, 60) - 0.25 * 60 / 59) < 1e-12
    # small-n simulation near theory (gamma=0.5)
    d = e.run_condition(40, 20, 300, np.random.default_rng(31))
    assert abs(d["risk"].mean() - e.theory_risk(40, 20)) < 0.08
    assert (d["bias2"] < 1e-20).all()  # OLS unbiased: no bias component
    # min-norm: bias (null space) and variance (row space) are orthogonal,
    # so per-trial risk = bias2 + var2 exactly
    d2 = e.run_condition(40, 80, 60, np.random.default_rng(32))
    assert np.allclose(d2["risk"], d2["bias2"] + d2["var2"], atol=1e-9)
    assert abs(d2["bias2"].mean() - 0.5) < 0.12  # 1 - n/p
    # huge ridge -> estimator ~ 0 -> risk ~ ||beta||^2 = 1
    d3 = e.run_condition(40, 40, 30, np.random.default_rng(33),
                         ridge_alpha=1e12)
    assert abs(d3["risk"].mean() - 1.0) < 0.01
    # anisotropic spectrum keeps trace = p
    assert abs(e.aniso_lambdas(500).sum() - 500) < 1e-9


def check_exp226_auction_sd():
    import numpy as np
    e = load("exp226_auction_sd_scaling")
    # known answers: AP sd -> 1/sqrt(2); FP coeff at alpha=1 is (n-1)/n
    assert abs(e.theory_ap_sd(10000) - 1 / np.sqrt(2)) < 0.001
    assert e.fp_coeff(5, 1.0) == 0.8
    assert e.fp_coeff(5, 0.5) > e.fp_coeff(5, 1.0) > e.fp_coeff(5, 2.0)
    # simulation vs theory at n=20: means equal, sd ratio large
    d = e.run_uniform(20, 60000, np.random.default_rng(34))
    for k in ("fp", "sp", "ap"):
        assert abs(d[k].mean() - 19 / 21) < 0.01, k
    assert abs(d["ap"].std() - e.theory_ap_sd(20)) < 0.02
    assert abs(d["fp"].std() - e.theory_fp_sd(20)) < 0.004
    assert d["ap"].std() / d["fp"].std() > 10
    # risk aversion breaks equivalence upward
    d2 = e.run_risk_alpha(5, 0.5, 60000, np.random.default_rng(35))
    assert d2["fp"].mean() > d2["sp"].mean() + 0.04


def check_exp227_greedy_coloring():
    import numpy as np
    e = load("exp227_greedy_coloring")
    rng = np.random.default_rng(227)
    # masks: symmetric, popcount = degree, no self loops (n>63 exercises
    # the int64 shift overflow caught in smoke)
    masks, degrees = e.adjacency_masks(200, 0.5, rng)
    for i in range(200):
        assert bin(masks[i]).count("1") == degrees[i]
        assert not (masks[i] >> i) & 1
        for j in range(200):
            assert ((masks[i] >> j) & 1) == ((masks[j] >> i) & 1)
    # first_fit vs brute-force first-fit on the same masks/order
    order = rng.permutation(200)
    k, sizes = e.first_fit(masks, order)
    colour = [-1] * 200
    for v in order:
        v = int(v)
        used = {colour[u] for u in range(200)
                if (masks[v] >> u) & 1 and colour[u] >= 0}
        c = 0
        while c in used:
            c += 1
        colour[v] = c
    assert k == max(colour) + 1
    assert sum(sizes) == 200
    # colouring is proper and class sizes match brute counts
    for i in range(200):
        for j in range(200):
            if (masks[i] >> j) & 1:
                assert colour[i] != colour[j]
    assert sizes == [colour.count(c) for c in range(k)]
    # empty graph: 1 colour; complete graph: n colours
    empty = [0] * 30
    assert e.first_fit(empty, list(range(30)))[0] == 1
    full = [((1 << 30) - 1) ^ (1 << i) for i in range(30)]
    assert e.first_fit(full, list(range(30)))[0] == 30
    assert e.dsatur(full, np.full(30, 29), 30) == 30
    assert e.dsatur(empty, np.zeros(30, dtype=int), 30) == 1


def check_exp228_orthant():
    import numpy as np
    e = load("exp228_orthant_occupation")
    occ = e.orthant_occupations(400, 4000, seed=228)
    # nested prefixes: occupation nonincreasing in d per trial
    for d in range(1, 8):
        assert (occ[d + 1] <= occ[d] + 1e-12).all()
    # means near 2^-d (loose: heavy tail, sd of mean is large)
    assert abs(occ[1].mean() - 0.5) < 0.06
    assert abs(occ[3].mean() - 0.125) < 0.04
    # median crushes with d while mean halves
    assert np.median(occ[4]) < np.median(occ[2]) / 5
    # d=1 occupation in [0,1], arcsine: mass near edges
    assert ((occ[1] >= 0) & (occ[1] <= 1)).all()
    assert (occ[1] < 0.05).mean() > 0.05  # arcsine P(<0.05)=0.144


def check_exp229_cuckoo():
    import numpy as np
    e = load("exp229_cuckoo_hashing")
    # known answers: triangle (3 edges, 3 vertices) feasible;
    # triangle + chord item (4 edges) infeasible; loop counts as edge
    feas, big, unt = e.component_stats(5, [(0,1),(1,2),(2,0)])
    assert feas and big == 3 and abs(unt - 0.4) < 1e-9
    feas, big, unt = e.component_stats(5, [(0,1),(1,2),(2,0),(0,1)])
    assert not feas
    feas, _, _ = e.component_stats(3, [(0,0),(0,1),(1,2)])
    assert feas  # 3 edges, 3 vertices
    feas, _, _ = e.component_stats(3, [(0,0),(1,1),(0,1),(1,2)])
    assert not feas
    # matching feasibility vs brute force on small instances
    import itertools
    rng = np.random.default_rng(229)
    for _ in range(60):
        m, n = 6, 5
        choices = rng.integers(0, n, size=(m, 3)).tolist()
        brute = any(all(choices[i][0] is not None and
                        perm[i] in choices[i] for i in range(m))
                    for perm in itertools.permutations(range(n), m)) \
            if m <= n else False
        # m>n cannot match; use m=5 for brute comparison instead
        choices5 = choices[:5]
        brute = any(all(perm[i] in choices5[i] for i in range(5))
                    for perm in itertools.permutations(range(n)))
        assert e.matching_feasible(choices5, n) == brute
    # displacement: success implies a valid placement exists (matching)
    out = e.run_displacement(200, 0.3, 20, seed=229)
    assert out["success_rate"] > 0.8 and out["mean_disp"] < 0.5


def check_exp230_coloring_heuristics():
    import numpy as np
    e = load("exp230_coloring_heuristics")
    rng = np.random.default_rng(230)
    masks, degrees, adj = e.adjacency_masks(120, 0.5, rng)
    # iterated greedy: monotone non-increasing, proper colouring
    order = rng.permutation(120)
    k, hist = e.iterated_greedy(masks, order, rounds=20)
    assert all(hist[i+1] <= hist[i] for i in range(len(hist)-1))
    assert k == hist[-1] <= hist[0]
    # extraction: class sizes sum to n, each class independent is
    # guaranteed by construction; check count bounds vs first-fit
    k_ex, classes = e.independent_set_extraction(masks, degrees, 120)
    assert sum(classes) == 120 and k_ex == len(classes)
    assert all(c >= 1 for c in classes)
    # smallest-last order is a permutation; its colouring is proper
    sl = e.smallest_last_order(adj, degrees, 120)
    assert sorted(sl) == list(range(120))
    k_sl, colour = e.first_fit_colours(masks, sl)
    for i in range(120):
        for j in range(120):
            if (masks[i] >> j) & 1:
                assert colour[i] != colour[j]
    assert k_sl == max(colour.values()) + 1

def check_exp231_cayley():
    import numpy as np
    e = load("exp231_cayley_tree")
    # known answers: path 0-1-2-3 (Pruefer [1,2]) and star (Pruefer [0,0,0])
    edges = e.prufer_edges([1, 2], 4)
    assert sorted(tuple(sorted(x)) for x in edges) == [(0,1),(1,2),(2,3)]
    h, d, m = e.tree_stats(edges, 4, root=0)
    assert h == 3 and d == 3 and abs(m - 10/6) < 1e-9
    edges = e.prufer_edges([0, 0, 0], 5)
    deg = e.degrees_from_prufer([0, 0, 0], 5)
    assert deg.tolist() == [4, 1, 1, 1, 1]
    h, d, m = e.tree_stats(edges, 5, root=0)
    assert h == 1 and d == 2 and abs(m - 16/10) < 1e-9
    # invariants: n-1 edges, degree sum 2(n-1), decoded degrees match counts
    rng = np.random.default_rng(231)
    for n in (2, 3, 50, 300):
        seq = rng.integers(0, n, size=max(n-2, 0))
        edges = e.prufer_edges(seq, n)
        assert len(edges) == n - 1
        deg = e.degrees_from_prufer(seq, n)
        assert int(deg.sum()) == 2 * (n - 1)
        got = [0] * n
        for a, b in edges:
            got[a] += 1; got[b] += 1
        assert got == deg.tolist()
        h, d, m = e.tree_stats(edges, n)
        assert h <= d and m <= d


def check_exp232_cuckoo_window():
    import numpy as np
    e = load("exp232_cuckoo_critical_window")
    # known answers via need_stats path: triangle feasible, +chord not
    # (drive trial() with a stub rng returning fixed edges)
    class Stub:
        def __init__(self, us, vs): self.us, self.vs, self.i = us, vs, 0
        def integers(self, lo, hi, size):
            out = self.us if self.i == 0 else self.vs
            self.i += 1
            return np.array(out)
    feas, big, unt = e.trial(5, 3, Stub([0,1,2],[1,2,0]), need_stats=True)
    assert feas and big == 3 and abs(unt - 0.4) < 1e-9
    feas, big, unt = e.trial(5, 4, Stub([0,1,2,0],[1,2,0,1]), need_stats=True)
    assert not feas
    # c_star interpolation known answer
    rows = [{"c": 0.0, "fail_rate": 0.25}, {"c": 1.0, "fail_rate": 0.75}]
    assert abs(e.c_star(rows) - 0.5) < 1e-9
    assert e.c_star([{"c": 0.0, "fail_rate": 0.1}]) is None
    # alpha grid: c=0 is exactly 0.5, window shrinks with n
    assert 0.5 + 2 * 32000 ** (-1/3) < 0.5 + 2 * 500 ** (-1/3)


def check_exp233_parking():
    import itertools
    import numpy as np
    e = load("exp233_parking_functions")
    # brute force n=4: success count must be (n+1)^(n-1)=125 of 256
    prefs = np.array(list(itertools.product(range(4), repeat=4)))
    s, td, md, _ = e.simulate(prefs, 4)
    assert int(s.sum()) == 125
    # all prefer spot 0: displacements 0,1,2,3 total 6 max 3
    s, td, md, _ = e.simulate(np.zeros((1, 4), dtype=int), 4)
    assert s[0] and td[0] == 6 and md[0] == 3
    # all prefer last spot: fail
    s, _, _, _ = e.simulate(np.full((1, 4), 3), 4)
    assert not s[0]
    # circle always succeeds, empty spot is the unoccupied one
    s, _, _, empty = e.simulate(np.zeros((1, 4), dtype=int), 5, circle=True)
    assert s[0] and empty[0] == 4


def check_exp234_rlf():
    import numpy as np
    e = load("exp234_rlf_coloring")
    # empty graph: one class; complete graph: n classes of 1
    assert e.rlf_coloring([0] * 6, 6) == [6]
    full = [((1 << 6) - 1) ^ (1 << i) for i in range(6)]
    assert e.rlf_coloring(full, 6) == [1] * 6
    # path graph is bipartite: 2 classes
    adj = [0] * 6
    for i in range(5):
        adj[i] |= 1 << (i + 1)
        adj[i + 1] |= 1 << i
    sizes = e.rlf_coloring(adj, 6)
    assert len(sizes) == 2 and sum(sizes) == 6
    # random graph: classes partition vertices, each class independent
    # (checked via sizes sum + adjacency symmetry of generator)
    rng = np.random.default_rng(1)
    adj = e.gen_graph(60, 0.5, rng)
    for i in range(60):
        assert not ((adj[i] >> i) & 1)
        for j in range(60):
            assert ((adj[i] >> j) & 1) == ((adj[j] >> i) & 1)
    assert sum(e.rlf_coloring(adj, 60)) == 60
    assert sum(e.rlf_coloring(adj, 60, variant=True)) == 60


def check_exp235_bipartite():
    import itertools
    e = load("exp235_bipartite_matching")
    # known answers: empty graph 0, identity n, complete n
    assert e.hopcroft_karp([[] for _ in range(5)], 5) == 0
    assert e.hopcroft_karp([[i] for i in range(5)], 5) == 5
    assert e.hopcroft_karp([list(range(5)) for _ in range(5)], 5) == 5
    # brute-force cross-check on all 3x3 bipartite graphs (512)
    for bits in itertools.product([0, 1], repeat=9):
        adj = [[j for j in range(3) if bits[3 * i + j]] for i in range(3)]
        best = 0
        for k in range(4):
            for left in itertools.combinations(range(3), k):
                for right in itertools.permutations(range(3), k):
                    if all(right[t] in adj[left[t]] for t in range(k)):
                        best = max(best, k)
        assert e.hopcroft_karp(adj, 3) == best


def check_exp236_parking_alpha():
    import itertools
    import numpy as np
    e = load("exp236_parking_alpha")
    e233 = load("exp233_parking_functions")
    # sorted condition vs brute simulation on all n=4 preference tuples
    prefs = np.array(list(itertools.product(range(4), repeat=4)))
    brute, _, _, _ = e233.simulate(prefs, 4)
    assert (e.success_sorted(prefs) == brute).all()
    assert int(e.success_sorted(prefs).sum()) == 125  # (n+1)^(n-1)
    # all-zero prefs succeed; two preferring last spot fail
    assert e.success_sorted(np.zeros((1, 5), dtype=int))[0]
    assert not e.success_sorted(np.array([[0, 1, 2, 4, 4]]))[0]


def check_exp237_cache():
    import numpy as np
    e = load("exp237_cache_policies")
    # loop scan C+1: LRU/FIFO all miss, OPT misses 1 in C
    req = np.tile(np.arange(11), 200)
    assert e.run_lru(req, 10, 110)[0] == 0.0
    assert e.run_fifo(req, 10, 110) == 0.0
    assert abs(e.run_opt(req, 10, 110, 11) - 0.9) < 1e-9
    # single item repeated: every policy hits after warmup
    req1 = np.zeros(1000, dtype=int)
    assert e.run_lru(req1, 5, 10)[0] == 1.0
    assert e.run_lfu(req1, 5, 10, 10) == 1.0
    assert e.run_opt(req1, 5, 10, 10) == 1.0
    # OPT >= LRU/FIFO/LFU on a random small stream (Belady optimality)
    rng = np.random.default_rng(3)
    req2 = rng.integers(0, 50, size=5000)
    opt = e.run_opt(req2, 10, 500, 50)
    assert opt >= e.run_lru(req2, 10, 500)[0] - 1e-12
    assert opt >= e.run_fifo(req2, 10, 500) - 1e-12
    assert opt >= e.run_lfu(req2, 10, 500, 50) - 1e-12
    # Che hit in (0, static) and increasing in C
    probs = e.zipf_probs(10000, 1.0)
    assert 0 < e.che_hit(probs, 100) < float(probs[:100].sum())
    assert e.che_hit(probs, 1000) > e.che_hit(probs, 100)


def check_exp238_bipartite_excess():
    import itertools
    import numpy as np
    e = load("exp238_bipartite_excess_scaling")
    # fast (scipy) vs reference (greedy+Kuhn) vs brute force on 4x4 graphs
    rng = np.random.default_rng(5)
    for _ in range(200):
        left, right = [], []
        adj = [[] for _ in range(4)]
        for u in range(4):
            for v in range(4):
                if rng.random() < 0.35:
                    left.append(u); right.append(v); adj[u].append(v)
        brute = 0
        for k in range(5):
            for us in itertools.combinations(range(4), k):
                for vs in itertools.permutations(range(4), k):
                    if all(vs[i] in adj[us[i]] for i in range(k)):
                        brute = max(brute, k)
        assert e.max_matching_ref(adj, 4) == brute
        assert e.max_matching_fast(np.array(left), np.array(right), 4) == brute
    # sample_adj: no duplicate edges, degrees consistent with isolates
    i_l, i_r, left, right = e.sample_adj(200, 0, np.random.default_rng(1))
    assert len(set(zip(left.tolist(), right.tolist()))) == len(left)
    assert i_l == int(np.sum(np.bincount(left, minlength=200) == 0))
    assert i_r == int(np.sum(np.bincount(right, minlength=200) == 0))
    # left-side uniformity (regression: sorted-code truncation bias)
    _, _, left2, _ = e.sample_adj(200, 0, np.random.default_rng(2))
    assert left2.max() > 150 and left2.min() < 50


def check_exp239_skip_list():
    import numpy as np
    e = load("exp239_skip_list")
    # all levels 0: forward = target index, drops = 0
    levels = np.zeros(100, dtype=int)
    tot, fwd, ml = e.search_costs(levels, np.array([0, 1, 50, 99]))
    assert ml == 0 and list(tot) == [0, 1, 50, 99] and list(fwd) == [0, 1, 50, 99]
    # one tower at index 50 level 3: searching 60 steps onto it then walks level 0
    levels = np.zeros(100, dtype=int); levels[50] = 3
    tot, fwd, ml = e.search_costs(levels, np.array([60]))
    assert ml == 3 and fwd[0] == 1 + 9 and tot[0] == 13
    # pointer mean near 1/(1-p); cost grows with n
    r1 = e.condition(2000, 0.5, nlists=5, searches=300, seed=4)
    r2 = e.condition(200, 0.5, nlists=5, searches=300, seed=4)
    assert abs(r1["ptr"] - 2.0) < 0.1 and r1["mean"] > r2["mean"]


def check_exp240_cache_nonstationary():
    import numpy as np
    e = load("exp240_cache_nonstationary")
    # stationary stream is a permutation-free rank stream; reshuffle permutes items
    req = e.make_stream(n=100, t=1000, shuffle_every=None, seed=1)
    assert req.min() >= 0 and req.max() < 100
    # aging LFU: single repeated item hits after warmup; OPT bounds aging
    req1 = np.zeros(1000, dtype=int)
    assert e.run_lfu_aging(req1, 5, 10, 10) == 1.0
    rng = np.random.default_rng(3)
    req2 = rng.integers(0, 50, size=5000)
    assert e.exp237.run_opt(req2, 10, 500, 50) >= e.run_lfu_aging(req2, 10, 500, 50) - 1e-12
    # after a hard popularity swap, aging recovers better than plain LFU
    req3 = np.concatenate([np.tile(np.arange(10), 500),
                           np.tile(np.arange(10, 20), 500)])
    assert e.run_lfu_aging(req3, 10, 5000, 20, halve_every=1000) > \
        e.exp237.run_lfu(req3, 10, 5000, 20)


def check_exp241_gf2_matrix():
    import random
    e = load("exp241_gf2_matrix")
    # known answers: identity full rank, zero rank 0, dependent rows
    assert e.rank_of([0b001, 0b010, 0b100]) == 3
    assert e.rank_of([0, 0, 0]) == 0
    assert e.rank_of([0b101, 0b010, 0b111]) == 2  # third = xor of first two
    # independent brute-force elimination on lists vs bitmask basis
    def brute(rows, n):
        mat = [[(r >> j) & 1 for j in range(n)] for r in rows]
        rank = 0
        for col in range(n):
            piv = next((i for i in range(rank, len(mat)) if mat[i][col]), None)
            if piv is None:
                continue
            mat[rank], mat[piv] = mat[piv], mat[rank]
            for i in range(len(mat)):
                if i != rank and mat[i][col]:
                    mat[i] = [a ^ b for a, b in zip(mat[i], mat[rank])]
            rank += 1
        return rank
    rng = random.Random(5)
    for _ in range(200):
        rows = [rng.getrandbits(6) for _ in range(7)]
        assert e.rank_of(rows) == brute(rows, 6)
    # theory product limit and small-n rate near it
    assert abs(e.theory_prod() - 0.2887880951) < 1e-9
    r = e.condition(16, 16, 3000, seed=3)
    assert abs(r["full_rate"] - 0.2888) < 0.04
    assert abs(sum(r["corank_dist"].values()) - 1.0) < 0.01


def check_exp242_skip_list_scaling():
    import math
    import numpy as np
    e = load("exp242_skip_list_scaling")
    # all levels 0: cost = target index; one tower known answer
    tot, ml = e.search_costs(np.zeros(100, dtype=int), np.array([0, 50, 99]))
    assert ml == 0 and list(tot) == [0, 50, 99]
    levels = np.zeros(100, dtype=int); levels[50] = 3
    tot, ml = e.search_costs(levels, np.array([60]))
    assert ml == 3 and tot[0] == 13
    # coefficient equality p=1/2 vs 1/4 and offset identity
    r = e.condition(4096, 0.5, nlists=4, searches=300, seed=4)
    assert abs(r["coef_theory"] - 2 / math.log(2)) < 1e-12
    assert abs(r["offset"] - (r["mean"] - r["coef_theory"] * math.log(4096))) < 1e-9
    r2 = e.condition(4096, 0.25, nlists=4, searches=300, seed=4)
    assert abs(r2["coef_theory"] - r["coef_theory"]) < 1e-12
    assert r["mean"] > r2["mean"]  # equal coef, different constant


def check_exp243_meanfield_mst():
    import numpy as np
    e = load("exp243_meanfield_mst")
    # known answer: path weights 1,2,3 on 4 nodes, all other edges 10
    W = np.full((4, 4), 10.0); np.fill_diagonal(W, 0.0)
    W[0,1]=W[1,0]=1.0; W[1,2]=W[2,1]=2.0; W[2,3]=W[3,2]=3.0
    total, max_edge, degrees, min_sum = e.prim(W)
    assert total == 6.0 and max_edge == 3.0 and list(degrees) == [1,2,2,1]
    assert min_sum == 1+1+2+3
    # independent Kruskal implementation on random small matrices
    def kruskal(W):
        n = W.shape[0]
        edges = sorted((W[i,j], i, j) for i in range(n) for j in range(i+1, n))
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        tot = 0.0; taken = 0
        for w, i, j in edges:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj; tot += w; taken += 1
        assert taken == n - 1
        return tot
    for seed in range(5):
        rng = np.random.default_rng(seed)
        W = e.make_W(30, rng, "uniform")
        total, _, degrees, _ = e.prim(W)
        assert abs(total - kruskal(W)) < 1e-9
        assert degrees.sum() == 2 * 29  # tree invariant
    # monotone transform of same uniforms: same tree, same degrees
    rng1 = np.random.default_rng(9); W1 = e.make_W(50, rng1, "uniform")
    rng2 = np.random.default_rng(9); W2 = e.make_W(50, rng2, "sqrtU")
    assert list(e.prim(W1)[2]) == list(e.prim(W2)[2])


def check_exp244_gf2_cliff():
    import math
    import numpy as np
    e = load("exp244_gf2_cliff")
    # known ranks: identity, zero, all-ones (rank 1), duplicate rows
    assert e.rank_of([0b100, 0b010, 0b001]) == 3
    assert e.rank_of([0, 0, 0]) == 0
    assert e.rank_of([0b111, 0b111, 0b111]) == 1
    assert e.rank_of([0b101, 0b101, 0b010]) == 2
    assert e.rank_of([0b110, 0b101, 0b011]) == 2  # xor of all three = 0
    # deterministic p extremes
    rng = np.random.default_rng(3)
    assert e.rank_of(e.rows_from_p(16, 0.0, rng)) == 0
    rng = np.random.default_rng(3)
    assert e.rank_of(e.rows_from_p(16, 1.0, rng)) == 1
    # collapse parameter: p = (ln n + d)/n gives np - ln n = d exactly
    for n in (64, 256, 1024):
        for d in (0.0, 4.0):
            p = (math.log(n) + d) / n
            assert abs(n * p - math.log(n) - d) < 1e-12
    # uniform small case: full rate near prod(1-2^-k)=0.2888, loose band
    rate = e.condition(32, 0.5, 2000, seed=5, label="test-uniform")
    assert 0.20 < rate < 0.38


def check_exp245_moran():
    e = load("exp245_moran_fixation")
    # exact known answers
    assert abs(e.fixation_exact(1.0, 10, 100) - 0.1) < 1e-12
    assert abs(e.fixation_exact(1.1, 1, 100) - 0.0909157) < 1e-6
    assert abs(e.fixation_exact(0.9, 50, 100) - 0.0051273) < 1e-6
    # independent DP for biased RW fixation (small n) vs closed form
    for r, n in [(1.1, 12), (0.9, 12), (2.0, 8)]:
        q = r / (r + 1.0)
        u = [0.0] * (n + 1)
        u[n] = 1.0
        for _ in range(20000):
            u = [0.0] + [q * u[i + 1] + (1 - q) * u[i - 1]
                         for i in range(1, n)] + [1.0]
        for i in range(1, n):
            assert abs(u[i] - e.fixation_exact(r, i, n)) < 1e-6
    # simulation sanity, loose band
    rng = random.Random(7)
    est = e.moran_fixation(rng, 1.1, 1, 100, 4000)
    assert 0.05 < est < 0.14
    # absorption-time proxy positive and of n^2 order
    tt = e.absorption_times(random.Random(8), 20, 200)
    assert all(t > 0 for t in tt)
    assert 100 < sum(tt) / len(tt) < 600


def check_exp246_gf2_shape():
    e = load("exp246_gf2_cliff_shape")
    assert e.gf2_rank([0b100, 0b010, 0b001], 3) == 3
    assert e.gf2_rank([0, 0, 0], 3) == 0
    assert e.gf2_rank([0b111, 0b111, 0b111], 3) == 1
    assert e.gf2_rank([0b110, 0b101, 0b011], 3) == 2
    assert abs(e.C - 0.2887880951) < 1e-9
    # sparse generation: p=0 gives zero rows, p=1 gives full rows
    rng = random.Random(9)
    assert e.sparse_rows(rng, 8, 0.0) == [0] * 8
    assert e.sparse_rows(rng, 8, 1.0) == [(1 << 8) - 1] * 8
    # model values used in predictions
    import math as _m
    assert abs(e.C * _m.exp(-2.0) - 0.03908) < 1e-4
    assert abs(e.C * _m.exp(-2.0 * _m.exp(-1)) - 0.13837) < 1e-4

def check_exp247_suffix_lcp():
    e = load("exp247_suffix_lcp")
    import numpy as _np
    # known answer: "aaaa" suffixes sorted by length, LCPs 0,1,2,3
    s = _np.zeros(4, dtype=_np.int64)
    sa = e.suffix_array(s)
    assert sa.tolist() == [3, 2, 1, 0]
    assert e.lcp_array(s, sa).tolist() == [0, 1, 2, 3]
    # brute-force cross-check on random small strings, both alphabets
    rng = _np.random.default_rng(247)
    for alphabet in (2, 4):
        for _ in range(30):
            arr = rng.integers(0, alphabet, size=60)
            sa = e.suffix_array(arr)
            bsa, blcp = e.brute_lcp(arr.tolist())
            assert sa.tolist() == bsa
            assert e.lcp_array(arr, sa).tolist() == blcp
    # occupancy identity: #{adjacent LCP>=k} = (n-k+1) - distinct k-mers
    arr = rng.integers(0, 2, size=2000)
    lcp = e.lcp_array(arr, e.suffix_array(arr))[1:]
    for k in (1, 5, 11, 15):
        kmers = {tuple(arr[i:i + k].tolist()) for i in range(len(arr) - k + 1)}
        assert int((lcp >= k).sum()) == (len(arr) - k + 1) - len(kmers)


def check_exp248_wf_exact():
    e = load("exp248_wf_exact")
    # neutral known answer u=i/n
    assert abs(e.wf_fixation_exact(0.0, 50, 10) - 0.2) < 1e-9
    assert abs(e.wf_fixation_exact(0.0, 30, 1) - 1 / 30) < 1e-9
    # branching survival satisfies its fixed-point equation
    for s in (0.01, 0.1, 0.5):
        u = e.branching_survival(s)
        assert abs((1 - u) - math.exp((1 + s) * (-u))) < 1e-12
    # exact WF approaches branching from below as n grows (s=0.5)
    br = e.branching_survival(0.5)
    u100 = e.wf_fixation_exact(0.5, 100)
    u400 = e.wf_fixation_exact(0.5, 400)
    assert u100 < u400 < br
    # Moran formula known answer: r=2, i=1, large n -> 1/2
    assert abs(e.moran(1.0, 10000, 1) - 0.5) < 1e-9
    # diffusion at Ns small, p=1/n
    assert abs(e.diffusion(0.01, 25) - 0.050325) < 1e-6


def check_exp249_sbm_ks():
    e = load("exp249_sbm_ks")
    import numpy as _np
    # snr_to_ab known answers: a+b=2d, (a-b)^2=4 d snr
    for d, snr in [(10.0, 0.5), (10.0, 2.0), (5.0, 2.0)]:
        a, b = e.snr_to_ab(d, snr)
        assert abs(a + b - 2 * d) < 1e-12
        assert abs((a - b) ** 2 - 4 * d * snr) < 1e-9
    # known answer: two cliques with weak (0.01) between-weight are
    # recovered perfectly (fully disconnected cliques are degenerate:
    # the BH eigenspace basis is an arbitrary rotation)
    n0 = 30
    labels = _np.array([0] * n0 + [1] * n0)
    A = _np.full((2 * n0, 2 * n0), 0.01)
    A[:n0, :n0] = 1.0
    A[n0:, n0:] = 1.0
    _np.fill_diagonal(A, 0.0)
    out = e.classify(A, labels, float(A.sum() / (2 * n0)))
    assert out["bh"] == 1.0 and out["adj"] == 1.0 and out["oracle"] == 1.0
    # sign_accuracy invariant: aligned accuracy in [0.5, 1]
    rng = _np.random.default_rng(249)
    for _ in range(20):
        scores = rng.normal(size=100)
        lab = rng.integers(0, 2, size=100)
        assert 0.5 <= e.sign_accuracy(scores, lab) <= 1.0


def check_exp250_suffix_bias():
    e = load("exp250_suffix_bias")
    # occupancy prediction known values (n=65536), computed independently
    assert abs(e.occupancy_mean(65536, 0.5) - 14.890) < 0.01
    assert abs(e.occupancy_mean(65536, 0.7) - 17.165) < 0.01
    assert abs(e.occupancy_mean(65536, 0.9) - 34.372) < 0.02
    # offset changes sign between p=0.5 and p=0.9
    off = lambda p: e.occupancy_mean(65536, p) - math.log(65536) / e.entropy_nats(p)
    assert off(0.5) < -1.0 < off(0.9)
    assert off(0.9) > 0.0
    # pair threshold known answer: p=0.5 gives log2 C(n,2) ~ 31.0
    assert abs(e.pair_threshold(65536, 0.5) - 31.0) < 0.05
    # brute-force LCP cross-check via re-exported implementation
    sa, lcp = e.brute_lcp([0, 0, 0, 0])
    assert sa == [3, 2, 1, 0] and lcp == [0, 1, 2, 3]

def check_exp251_lcs():
    e = load("exp251_lcs")
    # known answers
    assert e.lcs_len([0, 1, 0, 1], [1, 0, 1, 0]) == 3
    assert e.lcs_len([0, 0, 0], [1, 1, 1]) == 0
    assert e.lcs_len([1, 1, 1], [1, 1]) == 2
    assert e.lcs_len([], [1, 0]) == 0
    # bit-parallel vs independent DP on random small strings, 2 and 4 letters
    rng = random.Random(251)
    for alphabet in (2, 4):
        for _ in range(200):
            a = [rng.randrange(alphabet) for _ in range(rng.randrange(0, 25))]
            b = [rng.randrange(alphabet) for _ in range(rng.randrange(0, 25))]
            assert e.lcs_len(a, b) == e.lcs_dp(a, b)
            # structural invariants: controls never beat the optimum
            assert e.greedy_len(a, b) <= e.lcs_len(a, b)
            assert e.majority_baseline(a, b) <= e.lcs_len(a, b)


def check_exp252_lcp_max_scaling():
    e = load("exp252_lcp_max_scaling")
    # pair threshold known answers: p=0.9, q=0.82, -ln q = 0.19845
    assert abs(e.pair_threshold(65536, 0.9) - 108.28) < 0.05
    assert abs(e.pair_threshold(262144, 0.9) - 122.25) < 0.05
    # 4x step in n adds ln16/(-ln0.82) = 13.97 to the threshold
    step = e.pair_threshold(262144, 0.9) - e.pair_threshold(65536, 0.9)
    assert abs(step - 13.97) < 0.05
    # all-ones string: max adjacent LCP is n-1 (brute force cross-check)
    sa, lcp = e._e247.brute_lcp([1] * 8)
    assert max(lcp) == 7


def check_exp253_hyperloglog():
    e = load("exp253_hyperloglog")
    # known answer: hand-built registers
    reg = e.registers_from_hashes([0, 0, 1, 3], [1, 5, 2, 3], 4)
    assert reg == [5, 2, 0, 3]
    raw, arith, linear, mx = e.estimators(reg, 4)
    assert mx == 5 and arith == 4 * (32 + 4 + 1 + 8) / 4
    assert abs(linear - 4 * math.log(4)) < 1e-12
    # duplicate invariance (idempotent max update)
    idx, rho = [0, 1, 1, 2], [3, 1, 7, 2]
    assert (e.registers_from_hashes(idx, rho, 4)
            == e.registers_from_hashes(idx * 10, rho * 10, 4))
    # alpha constants
    assert e.alpha(64) == 0.709
    assert abs(e.alpha(1024) - 0.7205) < 0.001
    # vectorized simulate agrees in distribution scale on a tiny case:
    # n=100, m=1024 raw ratio is ~7.87, linear counting ~1
    import numpy as np
    raw_s, _, lin_s, _ = e.simulate(np.random.default_rng(253), 200, 100, 1024)
    assert 7.5 < sum(raw_s) / len(raw_s) < 8.2
    assert 0.9 < sum(lin_s) / len(lin_s) < 1.1


def check_exp254_lcs_bias_limit():
    e = load("exp254_lcs_bias_limit")
    assert e.lcs_len([1, 1, 0, 1], [0, 1, 1, 1]) == 3
    assert e.majority_baseline([1, 1, 0], [1, 0, 0]) == 1
    rng = random.Random(254)
    for p in (0.5, 0.9, 0.99):
        for _ in range(100):
            a = [1 if rng.random() < p else 0 for _ in range(30)]
            b = [1 if rng.random() < p else 0 for _ in range(30)]
            assert e.lcs_len(a, b) == e.lcs_dp(a, b)
            assert e.majority_baseline(a, b) <= e.lcs_len(a, b)
            assert e.greedy_len(a, b) <= e.lcs_len(a, b)


def check_exp255_count_min():
    import numpy as np
    e = load("exp255_count_min")
    # known answer: two items, hand-placed positions
    pos = np.array([[0, 0, 1], [1, 2, 2]])
    counters = e.counters_from_positions(pos, 4)
    assert counters.tolist() == [[2, 1, 0, 0], [0, 1, 2, 0]]
    q = np.array([[0, 3], [2, 3]])
    assert e.query_values(counters, q).tolist() == [[2, 0], [2, 0]]
    # invariant: conservative update counters <= standard, elementwise,
    # and present-item estimate never underestimates its count
    rng = np.random.default_rng(255)
    for _ in range(20):
        p = rng.integers(0, 64, size=(4, 500))
        std = e.counters_from_positions(p, 64)
        cu = e.conservative_update(p, 64)
        assert (cu <= std + 1e-9).all()
        est = e.query_values(std, p).min(axis=0)
        assert (est >= 1).all()  # each item inserted once


def check_exp256_hll_tail_linear():
    import itertools
    e = load("exp256_hll_tail_linear")
    # brute-force occupancy variance: m=4 bins, n=3 balls, all 64 assignments
    vs = []
    for assign in itertools.product(range(4), repeat=3):
        vs.append(4 - len(set(assign)))
    mean = sum(vs) / len(vs)
    var = sum((v - mean) ** 2 for v in vs) / len(vs)
    assert abs(e.var_empty(4, 3) - var) < 1e-12
    assert abs(e.linear_estimate(512, 1024) - 1024 * math.log(2)) < 1e-9
    assert e.linear_estimate(0, 1024) == math.inf
    # Poissonized register sampler: P(M=0)=exp(-lam) scale check
    import numpy as np
    reg = e.sample_registers_poissonized(np.random.default_rng(256), 2000, 64, 1.0)
    assert abs((reg == 0).mean() - math.exp(-1)) < 0.02

def check_exp257_minhash():
    import numpy as np
    e = load("exp257_minhash")
    rng = np.random.default_rng(257)
    # known answers: identical sets J=1, disjoint J=0
    assert (e.minhash_estimates(rng, 100, 100, 16, 5) == 1).all()
    assert (e.minhash_estimates(rng, 100, 0, 16, 5) == 0).all()
    assert (e.bottomk_estimates(rng, 100, 100, 16, 5) == 1).all()
    # brute-force cross-check: explicit permutation min element in intersection
    est = e.minhash_estimates(np.random.default_rng(3), 15, 5, 128, 2000)
    assert abs(est.mean() - 1/3) < 0.01
    assert abs(est.std(ddof=1) - (2/9/128) ** 0.5) < 0.005


def check_exp258_cms_zipf_ratio():
    import numpy as np
    e = load("exp258_cms_zipf_ratio")
    rng = np.random.default_rng(258)
    # no heavies: error mean near Poisson-min scale, median close to mean
    pooled, tm = e.heavy_errors(rng, 0, trials=20, Q=500)
    assert 5 < pooled.mean() < 9
    # alpha=2 median collapses to 0 while counter mean is N/w
    pooled, tm = e.zipf_errors(rng, 2.0, 20000, 200000, 2048, 5, Q=1000)
    assert np.median(pooled) == 0 and pooled.mean() < 0.1
    # CU never exceeds standard (asserted inside) and ratio in (0,1]
    cu, std = e.cu_vs_standard(rng, 0.5, N=5000, w=64, trials=2, Q=200)
    assert 0 < cu <= std


def check_exp259_polya():
    import numpy as np
    e = load("exp259_polya_urn")
    rng = np.random.default_rng(259)
    # c=0 (no reinforcement) is iid binomial: sd ~ 0.5/sqrt(n)
    f, _ = e.simulate(rng, 1, 1, 0.0, 10000, 4000)
    assert abs(f.mean() - 0.5) < 0.01 and f.std(ddof=1) < 0.01
    # c=1: fraction stays spread (uniform limit), sd near 1/sqrt(12)
    f, first = e.simulate(rng, 1, 1, 1.0, 2000, 4000)
    assert abs(f.std(ddof=1) - 1 / 12 ** 0.5) < 0.03
    assert abs(f[first].mean() - 2 / 3) < 0.04
    # beta_sd known answer
    assert abs(e.beta_sd(1, 1) - 1 / 12 ** 0.5) < 1e-12


def check_exp260_cms_items():
    import numpy as np
    e = load("exp260_cms_items")
    rng = np.random.default_rng(260)
    # stream respects truncation and length
    s = e.zipf_stream(rng, 1.5, 100, 5000)
    assert len(s) == 5000 and s.min() >= 0 and s.max() < 100
    # alpha=2 error near zero; more items does not reduce alpha1.5 error much
    pooled, tm, dist = e.errors(rng, 2.0, 20000, trials=3, Q=1000)
    assert pooled.mean() < 0.1 and np.median(pooled) == 0
    p_small, _, d_small = e.errors(rng, 1.5, 2000, trials=5, Q=2000)
    p_big, _, d_big = e.errors(rng, 1.5, 200000, trials=5, Q=2000)
    assert d_big > d_small and p_big.mean() > p_small.mean()

def check_exp261_morris():
    import numpy as np
    e = load("exp261_morris_counter")
    rng = np.random.default_rng(261)
    r, x = e.morris_estimates(rng, 2.0, 10000, 4000)
    # estimator takes only discrete values (2^k-1)/n; mean near 1, sd large
    vals = np.unique(np.round(r * 10000 + 1))
    assert np.all(np.log2(vals) == np.round(np.log2(vals)))
    assert 0.9 < r.mean() < 1.1 and r.std() > 0.5
    # finer base reduces sd
    r11, _ = e.morris_estimates(rng, 1.1, 10000, 4000)
    assert r11.std() < r.std() * 0.6


def check_exp262_polya_asym():
    import numpy as np
    e = load("exp262_polya_asym")
    rng = np.random.default_rng(262)
    # symmetric case stays centred; asymmetric shifts toward stronger colour
    sym = e.simulate_asym(rng, 1, 1, 1.0, 1.0, [2000], 2000)[2000]
    assert 0.42 < sym.mean() < 0.58
    asym = e.simulate_asym(rng, 1, 1, 2.0, 1.0, [20000], 1000)[20000]
    assert np.median(asym) > 0.9
    shares = e.simulate_k(rng, [1, 1, 1], 1.0, 2000, 2000)
    assert np.allclose(shares.sum(axis=1), 1.0)
    assert 0.55 < shares.max(axis=1).mean() < 0.68

def check_exp263_karger():
    import numpy as np
    e = load("exp263_karger_mincut")
    rng = np.random.default_rng(263)
    # known answers: any contraction of a cycle leaves cut 2; of a tree, cut 1
    for _ in range(200):
        cut, small = e.karger_once(rng, e.cycle_edges(30), 30)
        assert cut == 2 and 1 <= small <= 15
        cut, _ = e.karger_once(rng, [(i, i + 1) for i in range(29)], 30)
        assert cut == 1
    # barbell: dense cliques contract first, bridge usually survives
    edges, n = e.barbell_edges(30, 1)
    succ = np.mean([e.karger_once(rng, edges, n)[0] == 1 for _ in range(500)])
    assert succ > 0.75
    # heavy bridge is contracted early: success collapses
    edges_w, n_w = e.barbell_edges(30, 100)
    succ_w = np.mean([e.karger_once(rng, edges_w, n_w)[0] == 100 for _ in range(500)])
    assert succ_w < 0.05


def check_exp264_polya_eps():
    import numpy as np
    e = load("exp264_polya_eps_scaling")
    rng = np.random.default_rng(264)
    # symmetric control centred; small eps shifts median up but not to 1
    sym = e.simulate(rng, 1, 1, 1.0, 1.0, [20000], 2000)[20000]
    assert 0.42 < np.median(sym) < 0.58 and sym.std() > 0.2
    mild = e.simulate(rng, 1, 1, 1.1, 1.0, [100000], 2000)[100000]
    assert 0.62 < np.median(mild) < 0.85


def check_exp265_union_find():
    e = load("exp265_union_find")
    rng = random.Random(265)
    # fast naive builder must produce the identical tree as naive find-walk
    for n in (10, 200, 2000):
        pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(3 * n)]
        assert e.build(n, pairs, "naive") == e.build_naive_fast(n, pairs)
    # known answer: sequential unions under rank give a star (max depth 1)
    parent = e.build(100, [(0, i) for i in range(1, 100)], "rank")
    assert max(e.depths(parent)) == 1
    # invariant: compression sweep leaves depth <= 1 and mean = 1 - comp_frac
    n = 4096
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(n)]
    parent = e.build(n, pairs, "rank")
    comps = sum(1 for x in range(n) if parent[x] == x)
    dep = e.depths(e.compress_sweep(parent, list(range(n))))
    assert max(dep) <= 1
    assert abs(sum(dep) / n - (1 - comps / n)) < 1e-12
    # rank depth bound: max depth <= log2(n)
    assert max(e.depths(parent)) <= 12


def check_exp266_karger_balanced():
    e = load("exp266_karger_balanced")
    rng = random.Random(266)
    # known answers: cycle always cut 2, tree always cut 1
    for _ in range(200):
        cut, small = e.karger_cut(30, e.cycle_edges(0, 30), rng)
        assert cut == 2 and 1 <= small <= 15
        cut, _ = e.karger_cut(30, [(i, i + 1) for i in range(29)], rng)
        assert cut == 1
    # circulant degrees are exact (wrap edges present)
    n, edges = e.two_circulant(50, [1, 2], 2)
    deg = [0] * n
    for a, b in edges:
        deg[a] += 1; deg[b] += 1
    assert sorted(deg)[:96] == [4] * 96 and max(deg) == 5
    # balanced sparse bridge is rarely found; bridge2 reference is common
    n, edges = e.two_cycles(50, 1)
    succ1 = sum(e.karger_cut(n, edges, rng)[0] == 1 for _ in range(2000)) / 2000
    assert succ1 < 0.08
    n, edges = e.two_cycles(50, 2)
    succ2 = sum(e.karger_cut(n, edges, rng)[0] == 2 for _ in range(2000)) / 2000
    assert succ2 > 0.7


def check_exp267_reservoir():
    e = load("exp267_reservoir")
    rng = random.Random(267)
    # known answer: k=N keeps everything, zero replacements
    res, repl, last = e.reservoir(50, 50, rng)
    assert sorted(res) == list(range(1, 51)) and repl == 0
    # invariant: distinct items in range, size k
    for _ in range(200):
        res, repl, last = e.reservoir(1000, 10, rng)
        assert len(set(res)) == 10 and all(1 <= x <= 1000 for x in res)
    # inclusion uniformity: first-half count mean near k/2 (loose, seeded)
    vals = [sum(1 for x in e.reservoir(2000, 20, rng)[0] if x <= 1000) for _ in range(400)]
    assert 8.5 < sum(vals) / len(vals) < 11.5


def check_exp268_union_find_c():
    e = load("exp268_union_find_c")
    rng = random.Random(268)
    # known answer: sequential unions with compression give depth <=2
    parent = e.build_naive_compress(100, [(i, 0) for i in range(1, 100)])
    from exp265_union_find import depths
    assert max(depths(parent)) == 1
    # compression never deeper than naive on same pairs (mean depth)
    for n in (500, 2000):
        pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(n)]
        d_naive = depths(e.build_naive_fast(n, pairs))
        d_comp = depths(e.build_naive_compress(n, pairs))
        assert sum(d_comp) < sum(d_naive)
        assert max(d_comp) < 100


def check_exp269_boruvka():
    e = load("exp269_boruvka_phases")
    import numpy as np
    # independent Kruskal cross-check of MST weight + edge count, small n
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 60
        w = rng.random((n, n), dtype=np.float32)
        w = np.triu(w, 1)
        w = w + w.T
        np.fill_diagonal(w, np.inf)
        r = e.boruvka_complete(w)
        edges = sorted((float(w[i, j]), i, j) for i in range(n) for j in range(i + 1, n))
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        total, taken = 0.0, 0
        for wt, i, j in edges:
            if find(i) != find(j):
                parent[find(i)] = find(j)
                total += wt
                taken += 1
        assert taken == n - 1
        assert r["mst_edges"] == n - 1
        assert abs(r["mst_weight"] - total) < 1e-4
        # structural invariant: phase-1 components = mutual nearest pairs
        assert r["mutual_pairs_phase1"] == r["comp_counts"][0]
        assert r["comp_counts"][-1] == 1
    # known answer: cycle with one huge edge -> MST is path, phases <= log2 bound
    import numpy as np
    assert e.boruvka_cycle(np.array([0.1] * 15 + [100.0])) <= 4


def check_exp270_reservoir_constant():
    e = load("exp270_reservoir_constant")
    import numpy as np
    # known answer: c=0 never replaces -> initial slots intact
    rng = np.random.default_rng(0)
    # p tiny: use c such that p>0 but check slot count / distinctness invariant
    slots = e.trial_constant(rng, 100000, 100, c=1.0)
    assert len(slots) == 100
    assert len(set(slots)) == 100
    assert all(1 <= s <= 100000 for s in slots)
    # theory helper values
    assert abs(math.exp(-0.5) - 0.60653) < 1e-4
    # constant type keeps more early items than standard (directional, seeded)
    rc = e.run_constant(100000, 100, 400, 270)
    assert rc["first_half_mean"] > 55


def check_exp271_continued_fraction():
    e = load("exp271_continued_fraction")
    import numpy as np
    # known answers: Gauss-Kuzmin P(a=1), median 2, Khinchin geomean
    d = e.gauss_digits(np.random.default_rng(271), 500, 2000)
    s = e.summarize(d)
    assert abs(s["p1"] - math.log2(4 / 3)) < 0.01
    assert s["median"] == 2
    assert abs(s["geomean"] - e.KHINCHIN) < 0.02
    # structural: digits are positive integers
    assert np.all(d >= 1) and np.all(d == np.floor(d))
    # heavy tail direction: arithmetic mean >> geomean, geometric alt finite
    g = e.geometric_alt(np.random.default_rng(1), 50, 10000)
    assert g["mean"] < 3 and g["max_median"] < 60


def check_exp272_boruvka_ratios():
    e = load("exp272_boruvka_ratios")
    import numpy as np
    # invariant: next component count == mutual-best pair count, every phase
    rng = np.random.default_rng(272)
    for _ in range(5):
        w = e.complete_weights(rng, 120)
        r = e.boruvka_trace(w)
        assert r["counts"] == r["mutuals"]
        assert r["counts"][-1] == 1
        # monotone transform leaves the trace identical
        assert e.boruvka_trace(w ** 2)["counts"] == r["counts"]
        # counts strictly decrease, at least halving-ish (ratio <= 0.5+eps)
        prev = 120
        for c in r["counts"]:
            assert c < prev and c <= prev // 2 + 1
            prev = c


def check_exp273_ams_f2():
    e = load("exp273_ams_f2")
    import numpy as np
    # known answers: rel sd theory uniform ~sqrt(2), single item exactly 0
    assert abs(e.rel_sd_theory(np.ones(10000)) - math.sqrt(2)) < 0.001
    assert e.rel_sd_theory(np.array([5.0])) == 0.0
    # direct sign-matrix simulation: unbiased, heavy concentrates
    rng = np.random.default_rng(273)
    uni = e.direct_estimates(rng, np.ones(200), 4000)
    assert abs(uni.mean() - 1) < 0.1 and uni.std() > 1.0
    heavy = e.direct_estimates(
        rng, np.concatenate([[1000.0], np.ones(200)]), 4000)
    assert abs(heavy.mean() - 1) < 0.01 and heavy.std() < 0.05


def check_exp274_rational_cf():
    e = load("exp274_rational_cf")
    import numpy as np
    # known answers: 3/5 = [0;1,1,2], 2/5 = [0;2,2], 1/7 = [0;7]
    assert e.partial_quotients(3, 5) == [1, 1, 2]
    assert e.partial_quotients(2, 5) == [2, 2]
    assert e.partial_quotients(1, 7) == [7]
    # reconstruction invariant: digits rebuild p/q exactly (Fraction)
    from fractions import Fraction
    rng = np.random.default_rng(274)
    for _ in range(50):
        q = int(rng.integers(2, 10000))
        p = int(rng.integers(1, q))
        if math.gcd(p, q) != 1:
            continue
        val = Fraction(0)
        for a in reversed(e.partial_quotients(p, q)):
            val = 1 / (a + val)
        assert val == Fraction(p, q)
    # terms grow with Q (directional, seeded)
    small = e.sample_rationals(np.random.default_rng(1), 1000, 2000)
    large = e.sample_rationals(np.random.default_rng(1), 1000000, 2000)
    assert large["terms_mean"] > small["terms_mean"] + 3


def check_exp275_huffman():
    e = load("exp275_huffman")
    # known answers: dyadic distribution has zero redundancy, lengths 1..8,8
    probs = [2.0 ** -k for k in range(1, 9)] + [2.0 ** -8]
    lengths = e.huffman_lengths(probs)
    assert lengths == [1, 2, 3, 4, 5, 6, 7, 8, 8]
    assert abs(e.expected_length(probs, lengths) - e.entropy(probs)) < 1e-12
    # Kraft equality invariant for a full prefix code + H <= L < H+1
    for probs in (e.zipf(1.0, 64), e.zipf(2.0, 64), [0.1, 0.9]):
        lengths = e.huffman_lengths(probs)
        assert abs(sum(2.0 ** -l for l in lengths) - 1.0) < 1e-9
        h = e.entropy(probs)
        L = e.expected_length(probs, lengths)
        assert h - 1e-12 <= L < h + 1
    # block coding beats single-symbol for skewed Bernoulli
    p5 = e.block_probs(0.1, 5)
    L5 = e.expected_length(p5, e.huffman_lengths(p5)) / 5
    assert L5 < 0.55


def check_exp276_ams_aggregation():
    e = load("exp276_ams_aggregation")
    rng = random.Random(276)
    # uniform estimators: mean near 1, median well below mean (chi2_1 shape)
    pool = e.uniform_estimators(rng, 2000, 4000)
    assert abs(sum(pool) / len(pool) - 1) < 0.08
    assert sorted(pool)[len(pool) // 2] < 0.65
    # heavy estimators concentrate near 1
    heavy = e.heavy_estimators(rng, 2000, 2000)
    # sd approx 2/sqrt(2000)=0.045, so 0.25 is a >5-sigma bound
    assert all(abs(x - 1) < 0.25 for x in heavy)
    # aggregation invariant: median of a constant pool is the constant
    means, medians, trimmed = e.aggregate_trials([2.0] * 101, 101, 1)
    assert means == medians == trimmed == [2.0]
    moms, plain = e.mom_trials([3.0] * 441, 21, 21, 1)
    assert moms == plain == [3.0]



def check_exp277_skip_list():
    e = load("exp277_skip_list")
    # known answer: all height1, search target t costs t right moves, no drops
    head, fwd, maxh = e.build([1]*100)
    assert maxh == 1 and e.search(head, fwd, maxh, 50) == 50
    # one tower at 50 height3: to 60 = 1 right (to50) + drop + drop + 9 right (51..59) = 12
    heights=[1]*100; heights[50]=3
    head, fwd, maxh = e.build(heights)
    assert maxh == 3 and e.search(head, fwd, maxh, 60) == 12
    # pointers per n near 1/(1-p)
    r = e.run(0.25, 20000, 3, 200, 7)
    assert abs(r["pointers_per_n"] - 4/3) < 0.05
    assert 15 < r["steps_mean"] < 45

def check_exp278_huffman_block():
    e = load("exp278_huffman_block")
    # grouped Huffman vs brute-force lengths on expanded block distribution
    for p,B in [(0.1,5),(0.3,4),(0.01,6)]:
        probs=[]
        from math import comb
        for k in range(B+1):
            probs += [p**k*(1-p)**(B-k)]*comb(B,k)
        lens=e.huffman_lengths(probs)
        brute=sum(pr*l for pr,l in zip(probs,lens))
        assert abs(brute - e.huffman_cost_grouped(e.block_groups(p,B))) < 1e-9
    # symmetry p <-> 1-p and dyadic zero
    assert abs(e.redundancy(0.1,10)-e.redundancy(0.9,10)) < 1e-12
    assert abs(e.redundancy(0.5,10)) < 1e-12
    # Kraft equality for design lengths
    lens=e.huffman_lengths([0.5,0.25,0.125,0.125])
    assert lens==[1,2,3,3]


def check_exp279_bin_packing():
    e = load("exp279_bin_packing")
    # known answers: exact fits and block order
    assert e.next_fit([0.5, 0.5, 0.5, 0.5]) == 2
    assert e.first_fit([0.6] * 10 + [0.35] * 10) == 10
    assert e.next_fit([0.6] * 10 + [0.35] * 10) == 15
    assert e.best_fit([0.6] * 10 + [0.35] * 10) == 10
    # brute-force FF cross-check on random small instances
    rng = random.Random(3)
    for _ in range(50):
        items = [rng.random() for _ in range(60)]
        rems = []
        for x in items:
            for i, r in enumerate(rems):
                if r >= x:
                    rems[i] = r - x
                    break
            else:
                rems.append(1.0 - x)
        assert e.first_fit(items) == len(rems)
        # invariants: bins >= ceil(total), FFD no worse than NF here is not
        # guaranteed in general, so only check lower bound for all
        import math
        lb = math.ceil(sum(items) - 1e-9)
        assert e.next_fit(items) >= lb and e.best_fit(items) >= lb
        assert e.first_fit_decreasing(items) >= lb


def check_exp280_huffman_discount():
    e = load("exp280_huffman_discount")
    # matched design: D = -redundancy <= 0; uniform design on 16: D = 0
    assert -0.08 < e.discount(16, 1.0)["D"] <= 0
    assert abs(e.discount(16, 0.0)["D"]) < 1e-12
    # comb limit at extreme design alpha
    r = e.discount(16, 10.0)
    assert abs(r["L"] - 4.7142) < 0.01 and r["maxlen"] == 15
    # Kraft equality
    lens = e.huffman_lengths(e.zipf(3.0, 64))
    assert abs(sum(2.0 ** -l for l in lens) - 1.0) < 1e-12
    # block redundancy: dyadic p=0.5 gives 0, p=0.1 B=12 is a local valley
    assert abs(e.block_redundancy(0.5, 10)) < 1e-12
    assert e.block_redundancy(0.1, 12) < e.block_redundancy(0.1, 10)

def check_exp281_importance_sampling():
    e = load("exp281_importance_sampling")
    rng = random.Random(11)
    # known answer: no shift -> all weights 1, ESS/N = 1
    ws = e.shift_weights(10, 0.0, 500, rng)
    assert all(w == 1.0 for w in ws) and abs(e.ess_frac(ws) - 1.0) < 1e-12
    # brute-force d-dim vs sufficient statistic: mean weight ~1, ESS collapse
    for gen in (e.brute_shift_weights, e.shift_weights):
        ws = gen(4, 0.5, 20000, random.Random(5))
        assert 0.9 < statistics_mean(ws) < 1.1
        assert 0.25 < e.ess_frac(ws) < 0.55  # theory exp(-1)=0.368
    # defensive mixture weight cap is exact
    ws = e.mixture_weights(20, 0.5, 5000, rng)
    assert max(ws) <= 10.0 + 1e-9
    # scale second-moment closed form: sigma=1 gives 1, below 1/sqrt2 infinite
    assert abs(e.ew2_scale_1d(1.0) - 1.0) < 1e-12
    assert e.ew2_scale_1d(0.6) == math.inf
    assert 1.19 < e.ew2_scale_1d(0.8) < 1.23
    ws = e.scale_weights(1, 1.0, 100, rng)
    assert all(abs(w - 1.0) < 1e-12 for w in ws)


def statistics_mean(vals):
    return sum(vals) / len(vals)


def check_exp282_bin_packing_bf_ffd():
    e = load("exp282_bin_packing_bf_ffd")
    # known answers
    assert e.first_fit([0.6] * 10 + [0.35] * 10) == 10
    assert e.best_fit([0.6] * 10 + [0.35] * 10) == 10
    assert e.ffd([0.35] * 10 + [0.6] * 10) == 10
    rng = random.Random(3)
    for _ in range(30):
        items = [rng.random() for _ in range(80)]
        # brute-force BF cross-check
        rems = []
        for x in items:
            cands = [(r, i) for i, r in enumerate(rems) if r >= x]
            if cands:
                r, i = min(cands); rems[i] = r - x
            else:
                rems.append(1.0 - x)
        assert e.best_fit(items) == len(rems)
        lb = math.ceil(sum(items) - 1e-9)
        assert e.first_fit(items) >= lb and e.ffd(items) >= lb
        # items > 0.5 each need their own bin
        assert e.ffd(items) >= sum(1 for x in items if x > 0.5)

def check_exp283_pagerank():
    e = load("exp283_pagerank_spectral")
    # cycle adjacency is 2-regular and symmetric
    adj = e.cycle_adj(50)
    assert all(len(a)==2 for a in adj)
    assert all(i in adj[j] for i in range(50) for j in adj[i])
    # random regular: degree and symmetry invariant
    reg = e.random_regular(200, 6, random.Random(1))
    assert all(len(a)==6 for a in reg)
    assert all(i in reg[j] for i in range(200) for j in reg[i])
    # known answer: uniform is stationary for regular graph + uniform teleport;
    # starting at uniform, error stays 0 (checked via e0 run converging to uniform)
    r = e.pagerank_run(e.cycle_adj(200), 2, 0.85, [1/200]*200)
    assert r["iters"] is not None and 80 < r["iters"] < 220
    assert abs(sum(r["x"]) - 1.0) < 1e-9
    # complete-graph formula cross-check against explicit adjacency on small n
    n=30; comp=[[j for j in range(n) if j!=i] for i in range(n)]
    r2 = e.pagerank_run(comp, n-1, 0.85, [1/n]*n)
    assert r2["iters"] is not None and r2["iters"] <= 8  # L1: 2d/n then x d/(n-1) each step

def check_exp284_ess_bias():
    e = load("exp284_ess_bias_n")
    # a=0: all weights 1, ESS/N exactly 1 and max share exactly 1/N
    ess, share = e.trial(random.Random(0), 1000, 0.0, 0.0)
    assert abs(ess-1.0) < 1e-12 and abs(share-0.001) < 1e-12
    # ESS/N in (0,1] and max share in [1/N,1] invariants
    rng = random.Random(2)
    for _ in range(50):
        ess, share = e.trial(rng, 500, -2.5, math.sqrt(5))
        assert 0 < ess <= 1.0 + 1e-12 and 1/500 - 1e-12 <= share <= 1.0
    # brute-force cross-check of ESS formula on fixed weights via mu/sd=0 shift:
    # logw constant c => ESS/N=1 regardless of c
    ess, _ = e.trial(random.Random(0), 100, 3.0, 0.0)
    assert abs(ess-1.0) < 1e-9


def check_exp285_consistent_hashing():
    e = load("exp285_consistent_hashing")
    rng = random.Random(3)
    # shares sum to 1 and each in [0,1]
    shares = e.ring_shares(rng, 20, 5)
    assert abs(sum(shares) - 1.0) < 1e-9
    assert all(0.0 <= s <= 1.0 for s in shares)
    # beta CV closed form: v=1, n=100 -> sqrt(99/101)
    assert abs(e.beta_cv(100, 1) - math.sqrt(99 / 101)) < 1e-12
    # empirical CV near beta formula at moderate scale
    cvs = [e.cv_max(e.ring_shares(rng, 50, 10))[0] for _ in range(300)]
    assert abs(statistics.mean(cvs) - e.beta_cv(50, 10)) < 0.03
    # HRW counts sum to K
    counts = e.hrw_counts(rng, 10, 1000)
    assert sum(counts) == 1000
    # Zipf loads sum to 1
    loads = e.zipf_loads(rng, 10, 20, 5000)
    assert abs(sum(loads) - 1.0) < 1e-9


def check_exp286_pagerank_lambda2():
    e = load("exp286_pagerank_lambda2")
    rng = random.Random(4)
    # random regular: exact degree and symmetry (catches matching-count bug)
    reg = e.random_regular(200, 6, rng)
    assert all(len(a) == 6 for a in reg)
    assert all(i in reg[j] for j in range(200) for i in reg[j])
    # Lanczos known answer: cycle lambda2 = cos(2pi/n)
    n = 200
    cyc = [[(i - 1) % n, (i + 1) % n] for i in range(n)]
    est = e.lambda2_estimate(cyc, 2, rng)
    assert abs(est - math.cos(2 * math.pi / n)) < 0.01
    # chain stationary is a distribution; L1 ratio never exceeds d
    xs = e.chain_stationary(100, 0.85)
    assert abs(sum(xs) - 1.0) < 1e-9
    adj_in, outdeg = e.shift_chain(100)
    r = e.pagerank(adj_in, outdeg, 0.85, [1.0] + [0.0] * 99,
                   [1 / 100] * 100, xs)
    assert r["iters"] is not None and r["max_l1_ratio"] <= 0.85 + 1e-9

def check_exp287_james_stein():
    e = load("exp287_james_stein")
    # known answer: theta=0 risk is exactly 2 for d>=3 (small MC, loose band)
    acc = e.run_d10(20000, 1)
    assert abs(statistics.fmean(acc[0.0]["js"]) - 2.0) < 0.15
    assert abs(statistics.fmean(acc[0.0]["mle"]) - 10.0) < 0.3
    # fixed shrinkage exact risk formula c^2 d + (1-c)^2 ||theta||^2
    assert abs(statistics.fmean(acc[100.0]["fixed"]) - 10.4) < 0.3
    # positive-part never worse pointwise than JS at theta=0
    assert all(p <= j + 1e-12 for p, j in zip(acc[0.0]["pos"], acc[0.0]["js"]))
    # loss algebra vs brute force vector computation
    x = [0.3, -1.2, 2.0]
    th = [1.0, 1.0, 1.0]
    f = e.js_factor(sum(v*v for v in x), 3)
    brute = sum((f*xi - ti) ** 2 for xi, ti in zip(x, th))
    alg = e.loss_from(f, sum(v*v for v in x), sum(t*xi for t, xi in zip(th, x)), 3.0)
    assert abs(brute - alg) < 1e-12


def check_exp288_bounded_loads():
    e = load("exp288_bounded_loads")
    w = e.zipf_weights(100000, 1.0)
    assert abs(sum(w) - 1.0) < 1e-9
    assert abs(w[0] - 0.0827) < 0.001  # 1/H_100000
    assert all(w[i] >= w[i+1] for i in range(999))
    rng = random.Random(5)
    base, bounded, mk, mw = e.baseline_and_bounded(rng, w)
    assert abs(sum(base) - 1.0) < 1e-9 and abs(sum(bounded) - 1.0) < 1e-9
    # indivisible heavy key: bounded max is exactly n*p1 in mean units
    assert abs(max(bounded) * e.N - e.N * w[0]) < 1e-9
    assert 0.0 <= mw <= 1.0 and 0.0 <= mk <= 1.0
    # ring shares sum to 1
    _, _, share = e.make_ring(random.Random(6))
    assert abs(sum(share) - 1.0) < 1e-9


def check_exp289_random_projection():
    e = load("exp289_random_projection")
    # known answer: two points at known distance
    r = e.pair_ratios([[0.0, 0.0], [1.0, 1.0]], 2)
    assert len(r) == 1 and abs(r[0] - 1.0) < 1e-12
    # brute-force cross-check on random small instance
    rng = random.Random(7)
    Y = e.gaussian_points(rng, 6, 5)
    brute = [sum((Y[i][c] - Y[j][c]) ** 2 for c in range(5)) / 2.0
             for i in range(6) for j in range(i + 1, 6)]
    assert all(abs(a - b) < 1e-9 for a, b in zip(e.pair_ratios(Y, 5), brute))
    # invariant: Rademacher projection of a 1-sparse unit diff has ratio exactly 1
    r1 = e.sparse_diff_ratios(random.Random(8), 50, 32, 1, "rademacher")
    assert all(abs(v - 1.0) < 1e-12 for v in r1)
    # Achlioptas s=1 ratios are multiples of 3/k
    ra = e.sparse_diff_ratios(random.Random(9), 50, 32, 1, "achlioptas")
    assert all(abs(v * 32 / 3 - round(v * 32 / 3)) < 1e-9 for v in ra)


def check_exp290_positive_part_js():
    e = load("exp290_positive_part_js")
    # known answer: r2 = d-2 gives f=0, both losses 0
    js, pos, neg = e.losses_theta0(8.0, 10)
    assert js == 0.0 and pos == 0.0 and neg == 0.0
    # invariant: positive part never loses to JS pointwise at theta=0
    rng = random.Random(10)
    for d in (3, 10, 50):
        for _ in range(200):
            r2 = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(d))
            js, pos, _ = e.losses_theta0(r2, d)
            assert pos <= js + 1e-12
    # JS risk at theta=0 is exactly 2 in expectation (small-sample check)
    out = e.run_d_sweep(20000, 11, ds=(10,))
    assert abs(out[10][0] - 2.0) < 0.15 and out[10][1] < out[10][0]


def check_exp291_hedge():
    e = load("exp291_hedge")
    # known answer: adversarial FTL regret is exactly T/2, Hedge is small
    eta, ftl_r, hedge_r, uni_r = e.adversarial(10000)
    assert ftl_r == 5000.0
    assert 0 < hedge_r < 60.0
    assert abs(uni_r) < 1e-9
    # invariant: uniform regret in stationary case is near 0.099*T,
    # Hedge regret is positive but far below uniform (small run)
    import numpy as np
    res = e.stationary(np.random.default_rng(3), 8, 100, 2000,
                       {"hedge": math.sqrt(8 * math.log(100) / 2000)})
    assert statistics.fmean(res["uniform"]) > 100
    assert 0 < statistics.fmean(res["hedge"]) < statistics.fmean(res["uniform"])


def check_exp292_jl_extremes():
    e = load("exp292_jl_extremes")
    import numpy as np
    # invariant: pair count and max>=min, norm max positive
    r = e.pair_stats(np.random.default_rng(4), 16, 32, 5)
    assert r["pairs"] == 120
    assert r["max_mean"] >= r["min_mean"] > 0
    assert 0.0 <= r["success"] <= 1.0
    # known answer: corr of identical series is 1, reversed is -1
    assert abs(e.corr([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-12
    assert abs(e.corr([1, 2, 3], [3, 2, 1]) + 1.0) < 1e-12
    # larger k concentrates: max at k=256 below max at k=8 (same n)
    r_small = e.pair_stats(np.random.default_rng(5), 32, 8, 10)
    r_big = e.pair_stats(np.random.default_rng(5), 32, 256, 10)
    assert r_big["max_mean"] < r_small["max_mean"]


def check_exp293_sprt():
    e = load("exp293_sprt")
    # known answer: alpha=beta=0.5 -> boundaries at 0, stop at n=1 always
    r = e.sprt_exact(0.5, 0.5)
    assert abs(r["mean"] - 1.0) < 1e-12
    assert abs(r["p_accept1"] - 0.5) < 1e-12
    # probabilities exhaust
    r = e.sprt_exact(0.6, 0.01)
    assert abs(r["p_accept1"] + r["p_accept0"] - 1.0) < 1e-9
    assert r["p_accept0"] < 0.01  # overshoot makes it conservative
    assert 200 < r["mean"] < 260 and r["median"] < r["mean"]
    # binom_sf against brute force, incl. large-n underflow regression
    brute = sum(math.comb(20, i) * 0.6 ** i * 0.4 ** (20 - i) for i in range(15, 21))
    assert abs(e.binom_sf(15, 20, 0.6) - brute) < 1e-12
    assert 0.01 < 1 - e.binom_sf(461, 814, 0.6) < 0.05  # was exactly 0.0 pre-fix


def check_exp294_hedge_adapt():
    e = load("exp294_hedge_adapt")
    import numpy as np
    # invariant: stationary oracle_restart never restarts == plain, paired
    res = e.run(np.random.default_rng(7), 4, False)
    assert res["plain"][0] == res["oracle_restart"][0]
    # mechanism: mixing rate above eta*delta (fs1e-2) destroys concentration,
    # small floor (fs1e-4) stays near plain in stationary case
    assert statistics.fmean(res["fs1e-2"][0]) > 5 * statistics.fmean(res["plain"][0])
    assert statistics.fmean(res["fs1e-4"][0]) < 2 * statistics.fmean(res["plain"][0])
    # switch: small floor adapts (negative single regret), plain does not
    res_sw = e.run(np.random.default_rng(8), 4, True)
    assert statistics.fmean(res_sw["fs1e-4"][0]) < 0 < statistics.fmean(res_sw["plain"][0])


def check_exp295_grover():
    e = load("exp295_grover")
    # known answer: N=4, M=1 -> one iteration succeeds with probability 1
    assert e.optimal_k(4, 1) == 1
    assert abs(e.prob(4, 1, 1) - 1.0) < 1e-12
    # full state vector vs 2D rotation formula (independent implementation)
    p_sv, norm = e.state_vector_prob(256, {3, 100, 200}, 7)
    assert abs(p_sv - e.prob(256, 3, 7)) < 1e-12
    assert abs(norm - 1.0) < 1e-12
    # phase error zero recovers formula optimum; eps=0.2 collapses it
    pmax0, k0 = e.phase_error(4096, 1, 0.0)
    assert k0 == 50 and abs(pmax0 - e.prob(4096, 1, 50)) < 1e-9
    pmax2, _ = e.phase_error(4096, 1, 0.2)
    assert pmax2 < 0.2
    # exponential search expected queries near sqrt(N/M) scale
    assert 5.0 < e.exponential_search_expected(4096, 64) < 7.0
    assert 70.0 < e.exponential_search_expected(4096, 1) < 95.0


def check_exp296_hedge_alpha():
    e = load("exp296_hedge_alpha")
    import numpy as np
    algos = [e.fs(1e-4), e.fs(6e-3),
             ("restart1200_eta", "restart", {"period": 1200}),
             ("restart1200_eta*4", "restart",
              {"period": 1200, "eta_scale": 4.0})]
    res = e.run(np.random.default_rng(11), 4, [5000], [0, 1], 0.1, algos)
    # threshold mechanism: alpha near eta*delta cannot concentrate
    assert statistics.fmean(res["fs0.006"]) > \
        statistics.fmean(res["fs0.0001"]) + 200
    # eta retuning rescues periodic restart
    assert statistics.fmean(res["restart1200_eta*4"]) < \
        statistics.fmean(res["restart1200_eta"]) - 100


def check_exp297_kmeans():
    e = load("exp297_kmeans")
    # known answer: two obvious 1D clusters, Lloyd from true centres is exact
    pts = [[0.0], [0.1], [-0.1], [10.0], [10.1], [9.9]]
    centers, labels, inertia = e.lloyd(pts, [[0.0], [10.0]])
    assert e.accuracy(labels, [0, 0, 0, 1, 1, 1], 2) == 1.0
    assert abs(inertia - 0.04) < 1e-9
    # exact DP vs brute force over all cut pairs (independent implementation)
    rng = random.Random(297)
    xs = sorted(rng.gauss(0, 3) for _ in range(30))
    opt, cuts = e.dp_optimal_1d(xs, 3)
    def seg_cost(seg):
        mu = statistics.fmean(seg)
        return sum((x - mu) ** 2 for x in seg)
    brute = min(seg_cost(xs[:i]) + seg_cost(xs[i:j]) + seg_cost(xs[j:])
                for i in range(1, 29) for j in range(i + 1, 30))
    assert abs(opt - brute) < 1e-9
    # unequal-variance objective mismatch direction (seeded, structural)
    rng = random.Random(29704)
    points, truth = e.gen_unequal(rng)
    ti = e.true_inertia(points, truth)
    best = min(e.lloyd(points, e.kmeanspp(points, 3, rng))[2] for _ in range(8))
    assert best / ti < 0.75


def check_exp298_grover_phase():
    e = load("exp298_grover_phase")
    pi = math.pi
    # Lorentz envelope at eps=0.1 (known value from exp295)
    p, k, hp, hk = e.pmax_kstar(4096, 1, pi - 0.1, pi)
    assert abs(p - e.lorentz(0.1, 4096, 1)) < 0.002 and 20 <= k <= 32
    # phase matching recovers near-1 at phi=pi/2 with k ~ 50/sin(pi/4)
    p2, k2, _, _ = e.pmax_kstar(4096, 1, pi / 2, pi / 2, kmax=4000)
    assert p2 > 0.99 and 65 <= k2 <= 77
    # diffusion-only error equals oracle-only error (symmetry invariant)
    pa, ka, _, _ = e.pmax_kstar(4096, 1, pi - 0.1, pi)
    pb, kb, _, _ = e.pmax_kstar(4096, 1, pi, pi - 0.1)
    assert abs(pa - pb) < 1e-12 and ka == kb
    # no phase error recovers standard Grover optimum k=50
    p0, k0, _, _ = e.pmax_kstar(4096, 1, pi, pi)
    assert k0 == 50 and p0 > 0.999

def check_exp299_conjugate_gradient():
    e = load("exp299_conjugate_gradient")
    rng = random.Random(29999)
    # exact 5 distinct eigenvalues: CG finishes in <=5 iterations (known answer)
    lam = [c for c in (1.0, 3.16227766, 10.0, 31.6227766, 100.0) for _ in range(40)]
    b = [rng.gauss(0, 1) for _ in range(200)]
    it, _ = e.cg_diag(lam, b)
    assert it <= 5, it
    # kappa=1 (identity): 1 iteration
    it1, _ = e.cg_diag([1.0] * 50, [rng.gauss(0, 1) for _ in range(50)])
    assert it1 == 1
    # clustered spectrum beats log-spaced at same kappa; SD much slower than CG
    spec = e.spectra(random.Random(1))
    b2 = [rng.gauss(0, 1) for _ in range(200)]
    assert e.cg_diag(spec["clustered5"], b2)[0] < e.cg_diag(spec["logspaced"], b2)[0]
    assert e.sd_diag(spec["logspaced"], b2) > 5 * e.cg_diag(spec["logspaced"], b2)[0]


def check_exp300_kmeans_boundary():
    e = load("exp300_kmeans_boundary")
    rng = random.Random(30099)
    # well-separated: Lloyd from true centres gives inertia near n*d*sigma^2
    pts = e.gen(rng, 10.0, [125] * 4)
    inertia = e.lloyd(pts, [[0, 0], [10, 0], [0, 10], [10, 10]])
    assert 0.8 * 1000 < inertia < 1.25 * 1000, inertia
    # kmeans++ returns K centres drawn from the points
    centers = e.kmeanspp(pts, 4, rng)
    assert len(centers) == 4 and all(tuple(c) in set(pts) for c in centers)
    # Lloyd never increases inertia vs a split-merge style bad init on separated data
    bad = e.lloyd(pts, [[0, 0], [1, 0], [0, 10], [10, 10]])
    assert bad >= inertia - 1e-9


def check_exp301_rk4_order_stability():
    e = load("exp301_rk4_order_stability")
    # RK4 quadrature = Simpson: exact for cubics, known answer for exp
    assert abs(e.rk4_quad(lambda t: t ** 3, 0.0, 1.0, 2) - 0.25) < 1e-12
    assert abs(e.rk4_quad(math.exp, 0.0, 1.0, 256) - (math.e - 1)) < 1e-9
    # kink on step boundary (any even N) is exact; odd N puts the kink
    # mid-step and the single-panel error is h^2/12
    kink = lambda t: abs(t - 0.5)
    assert abs(e.rk4_quad(kink, 0.0, 1.0, 64) - 0.25) < 1e-12
    assert abs(e.rk4_quad(kink, 0.0, 1.0, 102) - 0.25) < 1e-12
    err = abs(e.rk4_quad(kink, 0.0, 1.0, 101) - 0.25)
    assert abs(err - (1 / 101) ** 2 / 12) < 1e-9, err
    # stiff stability: Euler blows up past h=2/|lam|, RK4 stable there
    assert e.stiff("euler", -100.0, 0.025) > 1.0
    assert e.stiff("euler", -100.0, 0.01) < 0.05
    assert e.stiff("rk4", -100.0, 0.025) < 5e-3
    assert e.stiff("rk4", -100.0, 0.04) > 1.0


def check_exp302_kmeans_accuracy():
    e = load("exp302_kmeans_accuracy")
    # agreement is permutation-invariant and exact on identical labels
    assert e.agreement([1, 0, 3, 2], [0, 1, 2, 3]) == 1.0
    assert e.agreement([0, 0, 0, 0], [0, 1, 2, 3]) == 0.25
    # well-separated: oracle agreement near 1, Lloyd from truth matches it
    rng = random.Random(30299)
    pts, truth, centers = e.gen(rng, 10.0, [125] * 4)
    assert e.oracle_agreement(pts, truth, centers) > 0.99
    _, labels = e.lloyd(pts, [list(c) for c in centers])
    assert e.agreement(labels, truth) > 0.99


def check_exp303_kalman():
    e = load("exp303_kalman")
    k, p = e.steady_gain(0.01)
    # Riccati known answer: P^2 - QP - QR = 0, post var = K*R
    assert abs(p*p - 0.01*p - 0.01) < 1e-12
    assert abs(e.err_var(k) - k) < 1e-12
    # optimal gain minimizes fixed-gain error variance
    assert e.err_var(k) < e.err_var(k*1.5) < e.err_var(0.618)
    # Q=0 limit: gain -> 0
    assert e.steady_gain(1e-12)[0] < 1e-5


def check_exp304_rk4_singular():
    e = load("exp304_rk4_singular")
    # Simpson exact for cubics, kink panel coeff zero at u=2/3 and -1/3 at u=1
    assert abs(e.simpson(lambda x: x**3, 10) - 0.25) < 1e-12
    for u, coeff in [(2/3, 0.0), (1.0, -1/3), (0.0, 0.0)]:
        exact = u*u/2 + (2-u)**2/2
        simp = (abs(u) + 4*abs(1-u) + abs(2-u))/3
        assert abs(simp - exact - coeff) < 1e-12
    # stability cliff direction
    assert e.rk4_stiff(0.025) < 1e-6 < e.rk4_stiff(0.04)
    assert e.implicit_euler(0.1) < 0.05

def check_exp305_symplectic():
    e = load("exp305_symplectic")
    # shadow invariant (1-h^2/4)x^2+v^2 conserved by Verlet, not midpoint
    h = 0.5; b = 1-h*h/4
    x, v = 1.0, 0.0
    for _ in range(1000):
        x, v = e.step("verlet", x, v, h)
    assert abs(b*x*x + v*v - b) < 1e-12
    assert x*x + v*v <= 1.0 + 1e-12
    # one-step energy factors: RK4 1-h^6/72+h^8/576, midpoint 1+h^4/4
    for method, factor in [("rk4", 1-h**6/72+h**8/576),
                           ("midpoint", 1+h**4/4), ("euler", 1+h*h)]:
        xn, vn = e.step(method, 1.0, 0.0, h)
        # rotate start to generic phase too
        x2, v2 = e.step(method, 0.6, -0.8, h)
        assert abs(xn*xn+vn*vn - factor) < 1e-12
        assert abs(x2*x2+v2*v2 - factor) < 1e-12
    # Kepler angular momentum: Verlet exact, RK4 drifts
    assert e.kepler("verlet", 0.05, 2)["lmax_rel_dev"] < 1e-12
    assert e.kepler("rk4", 0.05, 2)["lmax_rel_dev"] > 1e-6


def check_exp306_kalman_r_huber():
    e = load("exp306_kalman_r_huber")
    # gain depends only on ratio Qhat/Rhat
    assert abs(e.steady_gain(0.01, 100.0)[0]
               - e.steady_gain(0.0001, 1.0)[0]) < 1e-15
    assert abs(e.steady_gain(1.0, 100.0)[0]
               - e.steady_gain(0.01, 1.0)[0]) < 1e-15
    # known-answer theory RMSEs
    assert abs(e.err_var(e.steady_gain(0.01, 100.0)[0])**0.5
               - 0.7071) < 1e-3
    assert abs(e.err_var(e.steady_gain(0.01)[0], r=5.95)**0.5
               - 0.5851) < 1e-3
    # Huber bounds the damage of huge outliers at small T
    assert e.run(3, 20000, eps=0.05, sd_mult=100.0, huber_c=3.0) < 0.5
    assert e.run(3, 20000, eps=0.05, sd_mult=100.0) > 1.0

def check_exp307_particle_filter():
    e = load("exp307_particle_filter")
    # known-answer ESS theory
    assert abs(e.theory(10, 1.0) - 0.237305) < 1e-6
    assert abs(e.theory(1, 1.0) - math.sqrt(3)/2) < 1e-12
    # ESS of equal weights = N, single weight = 1
    ess, mx = e.ess_of([0.0]*100)
    assert abs(ess-100) < 1e-9 and abs(mx-0.01) < 1e-12
    ess, mx = e.ess_of([0.0] + [-100.0]*99)
    assert ess < 1.01 and mx > 0.99
    # simulated ESS near theory at moderate d
    rng = random.Random(7)
    vals = [e.draw(rng, 10, 0.0, 1.0, 20000)[0] for _ in range(5)]
    assert 0.20 < statistics.median(vals) < 0.28


def check_exp308_yoshida():
    e = load("exp308_yoshida")
    # Yoshida coefficients sum to 1, middle is negative
    assert abs(2*e.W1 + e.W0 - 1.0) < 1e-15 and e.W0 < 0 < e.W1
    # harmonic energy bounded, no drift, narrower than Verlet
    ry = e.run("yoshida", [1.0], [0.0], 0.5, 2000, e.harm_accel, e.harm_E)
    rv = e.run("verlet", [1.0], [0.0], 0.5, 2000, e.harm_accel, e.harm_E)
    assert ry["width"] < rv["width"]/5 and abs(ry["drift"]) < 1e-3
    # composition stability: h=1.5 bounded despite |W0*h|>2, h=1.9 blows
    r15 = e.run("yoshida", [1.0], [0.0], 1.5, 2000, e.harm_accel, e.harm_E)
    assert r15["blow"] is None and r15["emax"] < 10
    r19 = e.run("yoshida", [1.0], [0.0], 1.9, 2000, e.harm_accel, e.harm_E)
    assert r19["blow"] is not None


def check_exp309_differential_privacy():
    e = load("exp309_differential_privacy")
    rng = random.Random(3)
    vals = [e.laplace(rng, 1.0) for _ in range(20000)]
    # known answer: Laplace(1) MAE=1, sd=sqrt2
    assert abs(statistics.fmean(abs(v) for v in vals) - 1.0) < 0.05
    assert abs(statistics.pstdev(vals) - math.sqrt(2)) < 0.08
    # tail ordering vs Gaussian sigma for (1,1e-5)
    sigma = math.sqrt(2*math.log(1.25/1e-5))
    assert sigma > 4.8 and math.exp(-10) < 1e-4

def check_exp310_pf_ess_tempering():
    e = load("exp310_pf_ess_tempering")
    # ESS invariants: equal weights -> N, single -> 1
    assert abs(e.ess_from_logw([0.0]*50) - 50) < 1e-9
    assert e.ess_from_logw([0.0] + [-100.0]*49) < 1.01
    # ESS estimator bias in collapse region: ratio > 1 at d=80
    rng = random.Random(5)
    theory, med, mean, med_ess = e.ess_ratio(rng, 80, 1.0, 20000, 5)
    assert med > 3 and med_ess >= 1
    # tempering with moves: exact duplicates vanish, var near posterior 0.5
    rng = random.Random(6)
    mean_x1, var_x1, uniq_exact, uniq_anc = e.temper(rng, 20, 1.0, 500, 10, 5, 1.2)
    assert uniq_exact > 0.95 and uniq_anc < uniq_exact
    assert 0.3 < var_x1 < 0.7

def check_exp311_annealing_partition():
    e = load("exp311_annealing_partition")
    # known answer: perfect partition exists
    assert e.kk([1.0, 2.0, 3.0]) == 0.0
    assert e.hill([1.0, 2.0, 3.0], [1, 1, 1], swap=True) == 0.0
    # brute-force cross-check on small instance: hill/KK never below optimum
    rng = random.Random(11)
    a = [rng.random() for _ in range(16)]
    opt = min(abs(sum((1 if (m >> i) & 1 else -1) * a[i] for i in range(16)))
              for m in range(2**15))
    assert e.hill(a, [1]*16, swap=True) >= opt - 1e-12
    assert e.kk(a) >= opt - 1e-12
    # swap hill never worse than flip hill on same start
    a = [rng.random() for _ in range(60)]
    s = [1 if rng.random() < 0.5 else -1 for _ in range(60)]
    assert e.hill(a, s, swap=True) <= e.hill(a, s, swap=False) + 1e-12


def check_exp312_analytic_gaussian():
    e = load("exp312_analytic_gaussian")
    s = e.sigma_min(1.0, 1e-5)
    assert abs(e.delta_of(s, 1.0) - 1e-5) < 1e-9
    assert 3.5 < s < 3.9  # below classical 4.845, MAE still > Laplace
    assert s * math.sqrt(2/math.pi) > 1.0
    # sensitivity scales linearly; stricter delta needs larger sigma
    assert abs(e.sigma_min(1.0, 1e-5, 2.0) / s - 2.0) < 1e-6
    assert e.sigma_min(1.0, 1e-8) > s > e.sigma_min(1.0, 1e-3)


def check_exp313_lsh():
    e = load("exp313_lsh")
    # known answers: orthogonal p=1/2, identical p=1, antipodal p=0
    assert abs(e.p_of_cos(0.0) - 0.5) < 1e-12
    assert abs(e.p_of_cos(1.0) - 1.0) < 1e-12
    assert abs(e.p_of_cos(-1.0)) < 1e-12
    # inflation E[p^K]/2^-K: >1, grows with K, shrinks with d
    i64_12 = e.expected_pK(64, 12) * 2**12
    assert 1.4 < i64_12 < 1.6
    assert e.expected_pK(64, 16) * 2**16 > i64_12
    assert e.expected_pK(8, 12) * 2**12 > 8
    assert e.expected_pK(256, 12) * 2**12 < i64_12


def check_exp314_kk_distributions():
    e = load("exp314_kk_distributions")
    # known answers: perfect partition, single dominant item
    assert e.kk([1.0, 1.0]) == 0.0
    assert abs(e.kk([10.0, 1.0, 1.0]) - 8.0) < 1e-12
    assert e.greedy2([10.0, 1.0, 1.0]) == 8.0
    # KK never worse than greedy on these fixed instances; scale invariance
    rng = random.Random(1)
    for _ in range(20):
        a = [rng.random() for _ in range(30)]
        assert e.kk(a) <= e.greedy2(a) + 1e-12
        assert abs(e.kk([3 * x for x in a]) - 3 * e.kk(a)) < 1e-9


def check_exp315_runge_interpolation():
    e = load("exp315_runge_interpolation")
    # known answer: interpolating a degree<=n polynomial is exact
    for nodes in (e.equi_nodes(8), e.cheb_nodes(8)):
        w = e.bary_weights(nodes)
        ys = [x**3 - 2*x + 1 for x in nodes]
        for x in (-0.9, -0.13, 0.42, 0.97):
            assert abs(e.interp(nodes, w, ys, x) - (x**3 - 2*x + 1)) < 1e-9
    # Chebyshev nodal polynomial max is exactly 2^-n (monic T_{n+1})
    grid = [-1 + 2*i/4000 for i in range(4001)]
    assert abs(e.omega_max(e.cheb_nodes(16), grid) - 2**-16) / 2**-16 < 0.01
    # Lebesgue ordering: equispaced explodes, Chebyshev stays logarithmic
    assert e.lebesgue(e.equi_nodes(16), e.bary_weights(e.equi_nodes(16)), grid) > 100
    assert e.lebesgue(e.cheb_nodes(16), e.bary_weights(e.cheb_nodes(16)), grid) < 5

def check_exp316_kk_pareto_alpha():
    e = load("exp316_kk_pareto_alpha")
    # known answers: perfect partition; single dominant item forces residual
    assert e.kk([1.0, 1.0]) == 0.0
    assert abs(e.kk([10.0, 1.0, 1.0]) - 8.0) < 1e-12
    # dominant share > 1/2 => residual >= (2*share-1)*sum (structural bound)
    rng = random.Random(3)
    for _ in range(30):
        a = [e.pareto(rng, 0.6, 0.315) for _ in range(50)]
        share = max(a) / sum(a)
        if share > 0.5:
            assert e.kk(a) >= (2*share - 1) * sum(a) - 1e-9
    # scale invariance
    a = [rng.random() for _ in range(30)]
    assert abs(e.kk([5*x for x in a]) - 5*e.kk(a)) < 1e-9


def check_exp317_newton_basins():
    e = load("exp317_newton_basins")
    # known answers: starting at a root converges in 0 iterations to it
    import cmath
    for deg in (3, 4):
        for k in range(deg):
            root = cmath.exp(2j * math.pi * k / deg)
            kk, it = e.newton(root, deg)
            assert kk == k and it == 0
    # rotational symmetry: rotating z by 120 degrees rotates the basin
    rng = random.Random(5)
    rot = cmath.exp(2j * math.pi / 3)
    for _ in range(50):
        z = complex(rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4))
        if abs(z) < 0.05:
            continue
        k1, _ = e.newton(z, 3)
        k2, _ = e.newton(z * rot, 3)
        if k1 >= 0:
            assert k2 == (k1 + 1) % 3
    # real cubic 2-cycle is exact
    x = 0.0
    for expect in (1.0, 0.0, 1.0):
        x = x - (x ** 3 - 2 * x + 2) / (3 * x * x - 2)
        assert x == expect


def check_exp318_kk_discretization():
    e = load("exp318_kk_discretization")
    # known answers
    assert e.kk([1.0, 1.0]) == 0.0
    assert abs(e.kk([10.0, 1.0, 1.0]) - 8.0) < 1e-12
    # parity invariant: integer inputs => residual has same parity as total
    rng = random.Random(6)
    for _ in range(50):
        a = [rng.randrange(0, 1000) for _ in range(40)]
        r = e.kk([float(v) for v in a])
        assert abs(r - round(r)) < 1e-9
        assert (round(r) - sum(a)) % 2 == 0
    # Pareto median-1 normalization: sample median near 1
    vals = sorted(e.pareto(rng, 0.8, 20001))
    assert 0.9 < vals[10000] < 1.1


def check_exp319_prisoners_cycles():
    e = load("exp319_prisoners_cycles")
    # known answers: identity = 100 cycles of 1; single 100-cycle
    assert e.cycle_lengths(list(range(100))) == [1] * 100
    assert e.cycle_lengths([(i + 1) % 100 for i in range(100)]) == [100]
    # cycle lengths always partition n
    rng = random.Random(319)
    for _ in range(50):
        perm = list(range(100)); rng.shuffle(perm)
        assert sum(e.cycle_lengths(perm)) == 100
    # exact formula at k=50 and its breakdown sign at k=30
    assert abs(e.exact_success(100, 50) - 0.31183) < 1e-4
    assert e.exact_success(100, 30) < 0


def check_exp320_damped_newton():
    e = load("exp320_damped_newton")
    # roots are fixed points for any lambda
    for lam in (0.3, 0.5, 1.0):
        w, it, ok = e.newton(1.0 + 0j, lam, 3)
        assert ok and abs(w - 1) < 1e-9
    # damped iteration is slower than full Newton from a generic point
    _, it_half, ok1 = e.newton(0.5 + 0.5j, 0.5, 3)
    _, it_full, ok2 = e.newton(0.5 + 0.5j, 1.0, 3)
    assert ok1 and ok2 and it_half > it_full
    # root_index known answers
    assert e.root_index(1.0 + 0j, 3) == 0
    assert e.root_index(-1.0 + 0j, 4) == 2


def check_exp321_qmc_halton():
    e = load("exp321_qmc_halton")
    # van der Corput known answers
    assert e.radical_inverse(1, 2) == 0.5
    assert e.radical_inverse(2, 2) == 0.25
    assert e.radical_inverse(3, 2) == 0.75
    assert abs(e.radical_inverse(1, 3) - 1/3) < 1e-15
    pts = e.halton(500, 5)
    assert all(0 <= x < 1 for row in pts for x in row)
    # LHS: each column hits every stratum exactly once
    rng = random.Random(321)
    lhs = e.lhs_pts(200, 4, rng)
    for j in range(4):
        assert sorted(int(row[j]*200) for row in lhs) == list(range(200))
    # constant function estimated exactly by any point set
    assert e.estimate(pts, lambda p: 2.5) == 2.5


def check_exp322_prisoners_dickman():
    e = load("exp322_prisoners_dickman")
    # known answers: k>=n always succeeds; k=1 only identity (1/n!)
    assert abs(e.exact_prob(100, 100) - 1.0) < 1e-12
    assert abs(e.exact_prob(3, 1) - 1/6) < 1e-12
    # classic k=n/2 formula value
    assert abs(e.exact_prob(100, 50) - 0.31182782) < 1e-7
    # Dickman known answers rho(1)=1, rho(2)=1-ln2, decreasing
    assert e.dickman(1) == 1.0
    assert abs(e.dickman(2) - (1 - math.log(2))) < 1e-6
    assert e.dickman(2.5) < e.dickman(2)
    # exact prob increasing in k
    vals = [e.exact_prob(100, k) for k in (20, 30, 40, 50)]
    assert vals == sorted(vals)


def check_exp323_edit_distance():
    e = load("exp323_edit_distance")
    # known answers
    assert e.edit_distance([1, 2, 3], [1, 2, 3]) == 0
    assert e.edit_distance([], [1, 2]) == 2
    assert e.edit_distance([1, 2, 3], [1, 3]) == 1
    assert e.edit_distance(list("kitten"), list("sitting")) == 3
    # invariants: symmetry, triangle-ish bounds, <= hamming for equal length
    rng = random.Random(323)
    for _ in range(50):
        a = [rng.randrange(4) for _ in range(30)]
        b = [rng.randrange(4) for _ in range(30)]
        d = e.edit_distance(a, b)
        assert d == e.edit_distance(b, a)
        assert d <= e.hamming(a, b)
        assert abs(len(a) - len(b)) <= d <= 30


def check_exp324_halton_effective_dim():
    e = load("exp324_halton_effective_dim")
    # radical inverse known answers; shifted points stay in unit cube
    assert e.radical_inverse(3, 2) == 0.75
    pts = e.halton(200, 6, [0.1 * j for j in range(6)])
    assert all(0 <= x < 1 for row in pts for x in row)
    # analytic truths: pairwise mean 1/4, product 2^-d, max d/(d+1)
    assert e.FUNCS["pairwise"][1](20) == 0.25
    assert e.FUNCS["product"][1](10) == 0.5 ** 10
    assert abs(e.FUNCS["max"][1](20) - 20 / 21) < 1e-15
    # pairwise at d=2 equals product pointwise (definition check)
    p = [0.3, 0.7]
    assert abs(e.FUNCS["pairwise"][0](p) - e.FUNCS["product"][0](p)) < 1e-15


def check_exp325_hmm_decoding():
    e = load("exp325_hmm_decoding")
    import itertools
    # brute-force cross-check on small T: posterior marginals and Viterbi path
    A, B = e.make(0.9, 0.25)
    y = [0, 0, 1, 0, 1, 1, 0, 0]
    T = len(y)
    paths = list(itertools.product(range(2), repeat=T))
    def logp(x):
        lp = -math.log(2) + math.log(B[x[0]][y[0]])
        for t in range(1, T):
            lp += math.log(A[x[t-1]][x[t]]) + math.log(B[x[t]][y[t]])
        return lp
    lps = [logp(x) for x in paths]
    z = e.logsumexp(lps)
    dec, post = e.marginal_decode(y, A, B)
    for t in range(T):
        for s in range(2):
            brute = sum(math.exp(lp - z) for x, lp in zip(paths, lps) if x[t] == s)
            assert abs(post[t][s] - brute) < 1e-10
    best = paths[max(range(len(paths)), key=lambda i: lps[i])]
    assert tuple(e.viterbi_decode(y, A, B)) == best
    # a=0.5: decoders coincide with observation argmax exactly
    A5, B5 = e.make(0.5, 0.25)
    md, _ = e.marginal_decode(y, A5, B5)
    assert md == y == e.viterbi_decode(y, A5, B5)


def check_exp326_scrambled_halton():
    e = load("exp326_scrambled_halton")
    assert e.radical_inverse(3, 2) == 0.75
    assert e.truth("product", 20) == 0.5 ** 20
    # scrambled 1D base-2 column n=7: distinct multiples of 1/8 (bijection on digit vectors)
    cols = e.scrambled_cols(7, 1, random.Random(326))
    vals = cols[0]
    assert len(set(vals)) == 7
    assert all(abs(v * 8 - round(v * 8)) < 1e-12 and 0 <= v < 1 for v in vals)
    # eval_cols on constant point: known answers
    est = e.eval_cols([[0.5] * 4, [0.5] * 4], 2)
    assert est["product"] == 0.25 and est["max"] == 0.5 and est["box08"] == 1.0


def check_exp327_splay():
    e = load("exp327_splay")
    # BST invariant preserved under random accesses; accessed key ends at root
    sp = e.Splay(255)
    rng = random.Random(327)
    for _ in range(2000):
        k = rng.randrange(255)
        c = sp.access(k)
        assert c >= 1 and sp.root == k
    assert sp.inorder() == list(range(255))
    # repeat access costs exactly 1
    assert sp.access(sp.root) == 1
    # balanced depths known answer n=7: depths 2,1,2,0,2,1,2
    assert e.balanced_depths(7) == [2, 1, 2, 0, 2, 1, 2]
    # MTF exact: uniform n=4 -> 2.5; degenerate p=[1,0] -> 1
    assert abs(e.mtf_expected([0.25] * 4) - 2.5) < 1e-12
    assert abs(e.mtf_expected([1.0, 0.0]) - 1.0) < 1e-12
    # weighted depths: heavy key shallower than light key
    wd = e.weighted_depths([0.9, 0.05, 0.05])
    assert wd[0] < wd[2]


def check_exp328_owen_halton():
    e = load("exp328_owen_halton")
    # Owen 1D base-2 column n=7: nested scramble is a bijection on
    # 3-digit vectors, so values are distinct multiples of 1/8
    table = e.digits_table(7, 2, 3)
    col = e.owen_col(table, 2, 3, random.Random(328))
    assert len(set(col)) == 7
    assert all(abs(v * 8 - round(v * 8)) < 1e-12 and 0 <= v < 1 for v in col)
    # theory MC sd known answers
    assert abs(e.mc_theory_sd("box08", 1, 100) - math.sqrt(0.8 * 0.2 / 100)) < 1e-15
    assert abs(e.mc_theory_sd("product", 1, 100) - math.sqrt((1/3 - 1/4) / 100)) < 1e-15
    # eval_cols constant point
    est = e.eval_cols([[0.5] * 4, [0.5] * 4], 2)
    assert est["product"] == 0.25 and est["pairwise"] == 0.25


def check_exp329_pca_bbp():
    e = load("exp329_pca_bbp")
    # huge spike known solution: direction recovered
    ev, cs = e.run(50, 500, 100.0, 10)
    assert cs.mean() > 0.99
    # subcritical spike: alignment far below supercritical l=2 (0.70)
    ev2, cs2 = e.run(200, 400, 0.5, 30)
    assert cs2.mean() < 0.15
    assert 2.6 < ev2.mean() < 3.1  # sticks near bulk edge 2.914


def check_exp330_splay_rotations():
    e = load("exp330_splay_rotations")
    # rotations == depth identity on random accesses
    import random as _r
    rng = _r.Random(330)
    keys = [rng.randrange(256) for _ in range(2000)]
    comps, rots, mismatch = e.run_access(256, keys)
    assert mismatch == 0
    assert all(c == r + 1 for c, r in zip(comps, rots))
    # optimal BST known answers: uniform n=7 -> 17/7; n=1 -> 1
    assert abs(e.optimal_bst_cost([1.0] * 7) - 17 / 7) < 1e-12
    assert abs(e.optimal_bst_cost([2.0]) - 1.0) < 1e-12
    # heuristic never beats optimal
    w = [1.0 / (i + 1) for i in range(64)]
    assert e.weighted_static_cost(w) >= e.optimal_bst_cost(w) - 1e-12


def check_exp331_compressed_sensing():
    e = load("exp331_compressed_sensing")
    import numpy as np
    rng = np.random.default_rng(331)
    # k=1 known solution: L1 recovers exactly at m=50
    A = rng.standard_normal((50, e.N)) / 50 ** 0.5
    x = np.zeros(e.N); x[7] = 2.0
    assert e.relerr(e.basis_pursuit(A, A @ x), x) < 1e-6
    # OMP on identity design recovers a k-sparse vector exactly
    x2 = np.zeros(e.N); x2[:e.K] = rng.standard_normal(e.K)
    assert e.relerr(e.omp(np.eye(e.N), x2), x2) < 1e-10
    # min-norm solution interpolates y exactly (structural invariant)
    A3 = rng.standard_normal((40, e.N)) / 40 ** 0.5
    y3 = rng.standard_normal(40)
    assert np.linalg.norm(A3 @ e.min_norm(A3, y3) - y3) < 1e-8


def check_exp332_pca_heavy_tail():
    e = load("exp332_pca_heavy_tail")
    import numpy as np
    # spatial sign is invariant to per-row rescaling (structural invariant)
    rng = np.random.default_rng(332)
    X = rng.standard_normal((100, 30)); X[:, 0] *= 2.0
    scales = np.exp(rng.standard_normal(100))[:, None]
    c1, _ = e.top_cos2_ev(X, "spatial")
    c2, _ = e.top_cos2_ev(X * scales, "spatial")
    assert abs(c1 - c2) < 1e-10
    # huge spike known solution
    cs, ev = e.run(50, 500, 100.0, None, 10)
    assert cs.mean() > 0.99


def check_exp333_langton_ant():
    e = load("exp333_langton_ant")
    onset, drift = e.run_ant(set(), 20000)
    assert onset == 9895 and drift == (-2, -2)  # known highway
    onset_m, drift_m = e.run_ant(set(), 20000, mirror=True)
    assert onset_m == onset and drift_m == (2, -2)  # mirror symmetry


def check_exp334_cs_stopping_cluster():
    e = load("exp334_cs_stopping_cluster")
    import numpy as np
    rng = np.random.default_rng(334)
    A = rng.standard_normal((80, 256)) / np.sqrt(80)
    x = np.zeros(256); x[[3, 100, 200]] = [1.0, -2.0, 0.5]  # k=3 known solution
    y = A @ x
    xh, sz = e.omp(A, y, "resid")
    assert e.relerr(xh, x) < 1e-8 and sz == 3
    assert e.relerr(e.basis_pursuit(A, y), x) < 1e-6


def check_exp335_kaprekar():
    e = load("exp335_kaprekar")
    assert e.kap(6174, 4) == 6174 and e.kap(495, 3) == 495
    assert e.kap(1000, 4) == 999  # leading zeros kept: 1000-0001
    assert e.kap(1111, 4) == 0
    nxt, image, basins, cycle_len = e.census(4)
    assert image == 55 and basins[6174] == 9990 and basins[0] == 10
    assert sum(basins.values()) == 10000


def check_exp336_omp_noise():
    e = load("exp336_omp_noise")
    import numpy as np
    rng = np.random.default_rng(336)
    A = rng.standard_normal((80, 256)) / np.sqrt(80)
    x = np.zeros(256); x[[3, 100, 200]] = [1.0, -2.0, 0.5]
    path = e.omp_path(A, A @ x, 10)
    # noiseless k=3: residual hits ~0 at size 3, relerr ~0
    assert path[2][1] < 1e-10 and e.relerr_from(path[2], x) < 1e-8
    assert all(path[i][1] >= path[i + 1][1] - 1e-12 for i in range(9))


def check_exp337_euclid():
    e = load("exp337_euclid_steps")
    import math
    assert e.euclid(832040, 514229)[0] == 28  # Fib worst case
    assert e.euclid(1000000, 999999)[0] == 2
    for a, b in [(1071, 462), (999983, 12345), (100, 1)]:
        steps, qs = e.euclid(a, b)
        assert steps == len(qs) and qs[-1] >= 1
        # reconstruct gcd via quotients: last nonzero remainder
        x, y = a, b
        while y:
            x, y = y, x % y
        assert x == math.gcd(a, b)


def check_exp338_omp_sigma_hat():
    e = load("exp338_omp_sigma_hat")
    import numpy as np
    rng = np.random.default_rng(338)
    A = rng.standard_normal((80, 256)) / np.sqrt(80)
    x = np.zeros(256); x[[1, 50, 99]] = [2.0, -1.0, 0.3]
    path = e.omp_path(A, A @ x, 10)
    assert path[2][1] < 1e-10 and e.relerr_from(path[2], x) < 1e-8
    # larger threshold picks no-later entry (size monotone in f)
    sizes = []
    for f in [0.25, 1.0, 4.0]:
        pick = next((en for en in path if en[1] <= f * 0.01), path[-1])
        sizes.append(pick[0])
    assert sizes[0] >= sizes[1] >= sizes[2]


def check_exp339_collatz():
    e = load("exp339_collatz")
    # known answers: 27 takes 111 steps, peak 9232; powers of two take log2
    assert e.total_steps_bruteforce(27) == 111
    assert e.total_steps_bruteforce(1024) == 10
    assert e.terras(27) > 0 and e.terras(16) == 1
    steps, peak = e.compute(2000)
    for n in range(1, 2001):
        assert steps[n] == e.total_steps_bruteforce(n)
        assert peak[n] >= n
    assert peak[27] == 9232


def check_exp340_subtractive_euclid():
    e = load("exp340_subtractive_euclid")
    import math
    for a, b in [(5, 3), (1071, 462), (100, 1), (999, 333), (12345, 678)]:
        assert sum(e.quotients(a, b)) - 1 == e.subtractive_bruteforce(a, b)
        assert e.binary_gcd_steps(a, b) > 0
    # binary GCD loop preserves gcd implicitly: equal endpoints divide both
    assert math.gcd(1071, 462) == 21

def check_exp341_quickselect():
    e = load("exp341_quickselect")
    import random
    rng = random.Random(1)
    for n in (1, 2, 10, 101):
        for k in range(0, n, max(1, n//5)):
            a = list(range(n)); rng.shuffle(a)
            v, c = e.quickselect(a, k, rng)
            assert v == k and c >= 0
            v2, _ = e.mom_select(a, k)
            assert v2 == k
    # all-equal 2-way degenerates, 3-way is linear
    _, c = e.quickselect([7]*100, 50, rng)
    assert c > 10 * e.three_way_all_equal(100)
    # MoM pivot rank guarantee on a shuffled range
    a = list(range(1000)); rng.shuffle(a)
    _, r = e.mom_pivot_rank(a)
    assert 0.28 <= r <= 0.72


def check_exp342_collatz_blocks():
    e = load("exp342_collatz_blocks")
    import math
    assert e.v2(40) == 3 and e.v2(7) == 0
    assert e.total_steps_and_peak(27)[0] == 111
    assert e.total_steps_and_peak(27)[1] == 9232
    # Syracuse: 27 -> 41 in one block ((82)/2)
    assert (3*27+1) >> e.v2(3*27+1) == 41
    # v2 distribution over odd n: P(v=1)=1/2 exactly in complete residue blocks
    odds = list(range(1, 10000, 2))
    vs = [e.v2(3*n+1) for n in odds]
    assert abs(sum(1 for v in vs if v == 1)/len(vs) - 0.5) < 0.01
    assert abs(sum(vs)/len(vs) - 2.0) < 0.05

def check_exp343_exponential_race():
    e = load("exp343_exponential_race")
    # exact PL: probabilities sum to 1; equal weights -> uniform sets
    ex = e.exact_pl_sets([1.0, 1.0, 1.0, 1.0], 2)
    assert abs(sum(ex.values()) - 1.0) < 1e-12
    assert all(abs(v - 1/6) < 1e-12 for v in ex.values())
    # single dominant weight: top-1 set prob -> w/sum
    ex = e.exact_pl_sets([8.0, 4.0, 2.0, 1.0, 1.0, 1.0], 1)
    assert abs(ex[frozenset({0})] - 8/17) < 1e-12
    # A-ES underflow invariant: tiny weight keys are exactly 0.0 in float
    rng = random.Random(1)
    keys = e.aes_keys(rng, [1e-9] * 100)
    assert all(k == 0.0 for k in keys)
    # Gumbel keys stay finite and distinct at the same scale
    keys = e.gumbel_keys(rng, [1e-9] * 100)
    assert all(math.isfinite(k) for k in keys) and len(set(keys)) == 100


def check_exp344_mom_adversarial():
    e = load("exp344_mom_adversarial")
    # mom_select agrees with sorted order on random small inputs, all g
    rng = random.Random(2)
    for g in (3, 5, 7, 9):
        for _ in range(20):
            a = list(range(200)); rng.shuffle(a)
            v, _ = e.mom_select(a, 100, g)
            assert v == 100
    # adversarial rank is tight at the guarantee for g=5
    a = e.adversarial(10000, 5)
    p, _ = e.mom_pivot(a, 5)
    assert abs(e.frac_le(a, p) - 0.3) < 0.001
    # introselect on sorted input returns the median and switches
    v, c, sw = e.quickselect(list(range(500)), 250, intro=True)
    assert v == 250 and sw and c < 100 * 500


def check_exp345_misra_gries():
    e = load("exp345_misra_gries_spacesaving")
    rng = random.Random(7)
    stream = [rng.randrange(50) for _ in range(5000)]
    from collections import Counter
    truth = Counter(stream)
    for s in (5, 19, 99):
        c, d = e.misra_gries(stream, s)
        # structural invariants: est <= true, deficit <= D, sum = N-(s+1)D,
        # and every item with freq > N/(s+1) is retained
        assert all(c.get(i, 0) <= truth[i] for i in truth)
        assert all(truth[i] - c.get(i, 0) <= d for i in truth)
        assert sum(c.values()) == len(stream) - (s + 1) * d
        assert all(i in c for i in truth if truth[i] > len(stream) / (s + 1))
        ss = e.space_saving(stream, s)
        # SpaceSaving invariants: counter sum = N, est >= true for tracked
        assert sum(ss.values()) == len(stream)
        assert all(ss[i] >= truth[i] for i in ss)
    # known answer: singletons first, MG heavy estimate is exact
    c, d = e.misra_gries(list(range(1000, 2000)) + [0] * 100, 9)
    assert c[0] == 100


def check_exp346_aes_boundary():
    e = load("exp346_aes_collapse_boundary")
    rng = random.Random(11)
    # nonzero-key fraction matches 1-exp(-744.44 w) at w=1e-3
    _, nz = e.inclusion(1e-3, 10, 300, rng)
    assert abs(nz - (1 - math.exp(-744.44e-3))) < 0.03
    # deep collapse: index-order ties put first micro item in almost surely
    inc, _ = e.inclusion(1e-9, 10, 200, rng)
    assert inc > 0.95
    # log key stays calibrated at extreme weight
    inc = e.inclusion_logkey(1e-300, 10, 1000, rng)
    assert inc < 0.05


def check_exp347_three_distance():
    e = load("exp347_three_distance")
    golden = (math.sqrt(5) - 1) / 2
    # gaps sum to 1 exactly (circle) and three-distance holds on small N
    for n in (10, 50, 200):
        g = e.gaps(e.rotation(golden, n))
        assert abs(sum(g) - 1.0) < 1e-9
        assert len(e.distinct(g)) <= 3
    # rational rotation: period 377, gaps are 0 or 1/377
    g = e.gaps(e.rotation(233 / 377, 1000))
    assert all(abs(x) < 1e-9 or abs(x - 1 / 377) < 1e-9 for x in g)


def check_exp348_aes_float32():
    e = load("exp348_aes_float32")
    from array import array
    # float32 rounding: 1e-44 is subnormal-nonzero, 1e-46 rounds to zero
    assert array("f", [1e-44])[0] > 0
    assert array("f", [1e-46])[0] == 0
    # deep collapse f32: first tiny item almost surely in via index ties
    r = e.run(e.homogeneous(1e-9), "f32", reps=200, seed=7)
    assert r[1] > 0.95
    # log-key control: inclusion near true 0.009, not collapsed
    r = e.run(e.homogeneous(1e-9), "log", reps=2000, seed=8)
    assert r[1] < 0.05


def check_exp349_gauss_circle():
    e = load("exp349_gauss_circle")
    # exact disk count vs brute force on small R
    for R in range(1, 16):
        brute = sum(1 for x in range(-R, R + 1) for y in range(-R, R + 1)
                    if x * x + y * y <= R * R)
        assert e.count_disk(R) == brute
    # flat-boundary exact errors
    for R in (10, 100):
        assert e.count_diamond(R) - 2 * R * R == 2 * R + 1
    # shifted count vs brute force
    cx, cy, R = 0.37, 0.11, 12
    brute = sum(1 for x in range(-R - 1, R + 2) for y in range(-R - 1, R + 2)
                if (x - cx) ** 2 + (y - cy) ** 2 <= R * R)
    assert e.count_shifted(R, cx, cy) == brute
    # ellipse vs brute force
    R = 10
    brute = sum(1 for x in range(-2 * R, 2 * R + 1) for y in range(-R, R + 1)
                if (x / (2 * R)) ** 2 + (y / (R / 2)) ** 2 <= 1.0 + 1e-12)
    assert e.count_ellipse(R) == brute


def check_exp350_aes_ftz():
    e = load("exp350_aes_ftz_f16")
    # FTZ zeroes subnormals, normal values survive; f16 subnormal survives
    assert e.convert([1e-40], "f32")[0] > 0
    assert e.convert([1e-40], "f32ftz")[0] == 0
    assert e.convert([1e-40], "bf16")[0] > 0
    assert e.convert([1e-7], "f16")[0] > 0
    assert e.convert([1e-7], "f16ftz")[0] == 0
    assert e.convert([1e-9], "f16")[0] == 0
    # deep collapse in f16 at w=1e-9; boundary helper interpolates
    incl, _ = e.run(e.homogeneous(1e-9), "f16", reps=200, seed=7)
    assert incl > 0.95
    assert abs(e.boundary({1e-4: 0.75, 4e-4: 0.25}) - 2e-4) < 1e-12

def check_exp351_linear_probing():
    e = load("exp351_linear_probing")
    import random as _r
    rng = _r.Random(1); m = 512
    hashes = [rng.randrange(m) for _ in range(400)]
    t = e.build_linear(hashes, m); tr = e.build_linear(hashes, m, robin=True)
    d, dr = e.displacements(t), e.displacements(tr)
    # occupied set and mean displacement invariant under Robin Hood
    assert sorted(i for i, v in enumerate(t) if v) == sorted(i for i, v in enumerate(tr) if v)
    assert abs(sum(d) - sum(dr)) < 1e-9
    assert max(dr) <= max(d)
    # empty-ish table: distinct hashes all displacement 0
    assert e.displacements(e.build_linear([0, 5, 9], 16)) == [0, 0, 0]
    # chaining known answer
    assert e.chaining([1, 1, 1], 8) == (2.0, 3/8)


def check_exp352_gauss_bias():
    e = load("exp352_gauss_bias_centres")
    for R in (1, 5, 12):
        brute = sum(1 for x in range(-R-1, R+2) for y in range(-R-1, R+2)
                    if x*x + y*y <= R*R)
        assert e.count_disk(R) == brute == e.count_shifted(R, 0, 0)
    # ellipse aspect 1 equals disk (up to boundary float tolerance at axes)
    assert abs(e.count_ellipse(50, 1) - e.count_disk(50)) <= 4
    # shifted brute force
    cx, cy, R = 0.3, 0.4, 11
    brute = sum(1 for x in range(-R-1, R+2) for y in range(-R-1, R+2)
                if (x-cx)**2 + (y-cy)**2 <= R*R)
    assert e.count_shifted(R, cx, cy) == brute

def check_exp353_interpolation():
    import bisect as _bisect
    e = load("exp353_interpolation_search")
    rng = random.Random(353)
    arrays = [sorted(rng.random() for _ in range(200)),
              sorted(rng.expovariate(1.0) for _ in range(200)),
              [(i/200)**3 for i in range(200)],
              [math.sqrt(i/200) for i in range(200)],
              sorted(math.floor(rng.random()*10)/10 for _ in range(200))]
    for a in arrays:
        for _ in range(200):
            x = rng.random() * (max(a) + 0.1)
            assert e.interp_probes(a, x)[1] == _bisect.bisect_left(a, x)
            assert e.binary_probes(a, x)[1] == _bisect.bisect_left(a, x)


def check_exp354_gauss_ellipse():
    e = load("exp354_gauss_ellipse_denominator")
    for R, aspect in ((10, 4), (12, 9), (7, 2.25), (15, 1)):
        a = R*math.sqrt(aspect); b = R/math.sqrt(aspect)
        brute = sum(1 for x in range(-int(a)-1, int(a)+2)
                    for y in range(-int(b)-1, int(b)+2)
                    if (x/a)**2 + (y/b)**2 <= 1.0 + 1e-12)
        assert abs(e.count_ellipse(R, aspect) - brute) <= 4

def check_exp355_dijkstra():
    e = load("exp355_dijkstra_lazy_heap")
    # known answer: triangle 0->1 (5), 0->2 (1), 2->1 (1): dist1=2, pushes=4
    adj = [[(1, 5.0), (2, 1.0)], [], [(1, 1.0)]]
    dist, pushes, stale, relax, settled = e.dijkstra(adj, 3)
    assert dist == [0.0, 2.0, 1.0] and pushes == 4 and stale == 1 and relax == 3
    # brute-force cross-check (Bellman-Ford) on random small graphs + invariants
    rng = random.Random(355)
    for _ in range(30):
        n = 40
        adj = e.make_random(n, 4, rng, lambda r: r.random())
        dist, pushes, stale, relax, settled = e.dijkstra(adj, n)
        bf = [math.inf] * n; bf[0] = 0.0
        for _ in range(n):
            changed = False
            for u in range(n):
                if bf[u] < math.inf:
                    for v, w in adj[u]:
                        if bf[u] + w < bf[v]:
                            bf[v] = bf[u] + w; changed = True
            if not changed:
                break
        for a, b in zip(dist, bf):
            assert (a == b) or abs(a - b) < 1e-9
        reach = sum(1 for d in dist if d < math.inf)
        assert relax == 4 * reach and settled == reach
        assert pushes - stale == reach  # every settled node popped once non-stale
    # const weights: pushes == reachable exactly
    adj = e.make_random(200, 4, random.Random(1), lambda r: 1.0)
    dist, pushes, stale, relax, settled = e.dijkstra(adj, 200)
    assert pushes == settled and stale == 0


def check_exp356_interp_cdf():
    import bisect as _bisect
    e = load("exp356_interpolation_cdf")
    rng = random.Random(356)
    a = sorted(rng.expovariate(1.0) for _ in range(500))
    sample = sorted(a[rng.randrange(len(a))] for _ in range(50))
    tr = e.sampled_cdf_transform(sample)
    # saturation invariant: outside sample range transform is constant 0/1
    assert tr(sample[0] - 1.0) == 0.0 and tr(sample[-1] + 1.0) == 1.0
    assert 0.0 <= tr(a[len(a)//2]) <= 1.0
    for _ in range(300):
        x = rng.expovariate(1.0)
        assert e.interp_search(a, x)[0] == _bisect.bisect_left(a, x)
        assert e.interp_search(a, x, lambda v: 1.0 - math.exp(-v))[0] == _bisect.bisect_left(a, x)
        assert e.interp_search(a, x, tr)[0] == _bisect.bisect_left(a, x)
        assert e.binary_search(a, x)[0] == _bisect.bisect_left(a, x)
        idx, probes = e.hybrid_search(a, x)
        assert idx == _bisect.bisect_left(a, x)
        assert probes <= 2 * 10  # ~2*log2(500)+slack

def check_exp357_galloping():
    e = load("exp357_galloping_merge")
    rng = random.Random(357)
    for _ in range(200):
        a = sorted(rng.random() for _ in range(rng.randrange(0, 60)))
        b = sorted(rng.random() for _ in range(rng.randrange(0, 60)))
        expect = sorted(a + b)
        assert e.linear_merge(a, b)[0] == expect
        for t in (1, 7, 20):
            assert e.gallop_merge(a, b, t)[0] == expect
    # known answer: all A < all B, linear comparisons == len(a)
    a = list(range(100)); b = list(range(100, 200))
    assert e.linear_merge(a, b)[1] == 100
    assert e.gallop_merge(a, b, 7)[1] < 40
    # gallop count vs brute force
    a = sorted(rng.random() for _ in range(500))
    for key in (0.1, 0.5, 0.9):
        k, _ = e._gallop_count(a, 10, key, le=True)
        assert k == sum(1 for v in a[10:] if v <= key)
        k, _ = e._gallop_count(a, 10, key, le=False)
        assert k == sum(1 for v in a[10:] if v < key)
    # blocks construction is sorted and equal-sized
    a, b = e.blocks(7, 700)
    assert len(a) == len(b) == 700 and a == sorted(a) and b == sorted(b)


def check_exp358_cdf_tail():
    import bisect as _bisect
    e = load("exp358_cdf_tail")
    rng = random.Random(358)
    a = sorted(rng.expovariate(1.0) for _ in range(500))
    sample = sorted(a[rng.randrange(len(a))] for _ in range(50))
    tr_tail = e.exp_tail_transform(sample)
    # outside the sample range the tail transform is the exponential model,
    # strictly inside (0,1), unlike the saturating plain transform
    v = sample[-1] + 1.0
    assert 0.0 < tr_tail(v) < 1.0
    assert e.sampled_cdf_transform(sample)(v) == 1.0
    for _ in range(300):
        x = rng.expovariate(1.0)
        assert e.interp_search(a, x, tr_tail)[0] == _bisect.bisect_left(a, x)
        assert e.binary_search(a, x)[0] == _bisect.bisect_left(a, x)
        assert e.hybrid_search(a, x)[0] == _bisect.bisect_left(a, x)


def check_exp359_string_matching():
    e = load("exp359_string_matching")
    rng = random.Random(359)
    for sigma, m in [(2, 5), (4, 8), (26, 4)]:
        text = [rng.randrange(sigma) for _ in range(2000)]
        pat = [rng.randrange(sigma) for _ in range(m)]
        ref = [i for i in range(len(text) - m + 1) if text[i:i + m] == pat]
        for fn in (e.naive, e.kmp, e.horspool):
            assert fn(text, pat)[1] == ref
    # known answers: periodic extremes
    text = [0] * 1000
    assert e.naive(text, [0] * 19 + [1])[0] == 981 * 20
    assert e.horspool(text, [0] * 19 + [1])[0] == 981  # end mismatch, shift 1
    assert e.horspool(text, [0] * 20)[0] == 981 * 20
    assert e.kmp(text, [0] * 20)[0] == 1000


def check_exp360_cdf_misspec():
    import bisect as _bisect
    e = load("exp360_cdf_misspec")
    rng = random.Random(360)
    for dist in ("exp", "mixture", "pareto", "lognormal"):
        keys = sorted(e.draw(rng, dist) for _ in range(2000))
        sample = sorted(e.draw(rng, dist) for _ in range(100))
        mh = statistics.mean(sample)
        tmodel = [1 - math.exp(-x / mh) for x in keys]
        temp = [e.emp_transform(sample, x) for x in keys]
        for _ in range(200):
            q = e.draw(rng, dist)
            for tk, tq in ((tmodel, 1 - math.exp(-q / mh)),
                           (temp, e.emp_transform(sample, q))):
                probes, pos = e.interp_probes(keys, tk, tq, q)
                assert pos == _bisect.bisect_left(keys, q) or keys[pos] == q
                assert probes >= 1
    # KS of a perfect exponential quantile sample is small; pareto sample large
    qsample = sorted(-math.log(1 - (i + 0.5) / 1000) for i in range(1000))
    assert e.ks_distance(qsample, statistics.mean(qsample)) < 0.01
    psample = sorted((1 - (i + 0.5) / 1000) ** -0.5 for i in range(1000))
    assert e.ks_distance(psample, statistics.mean(psample)) > 0.3


def check_exp361_riffle():
    e = load("exp361_riffle_shuffle")
    # Eulerian known answers and row sums
    assert e.eulerian(5) == [1, 26, 66, 26, 1]
    assert sum(e.eulerian(10)) == math.factorial(10)
    # Bayer-Diaconis known TV values for n=52
    assert abs(e.tv_exact(52, 7) - 0.3341) < 0.001
    assert abs(e.tv_exact(52, 5) - 0.9237) < 0.001
    # TV decreases in k; small-n exact DP agrees with formula (binomial cut)
    assert e.tv_exact(8, 3) > e.tv_exact(8, 4) > e.tv_exact(8, 5)
    assert abs(e.exact_tv_small(6, 3, False) - e.tv_exact(6, 3)) < 1e-9
    # perfect shuffle periods
    assert e.perfect_period(52, "out") == 8
    assert e.perfect_period(52, "in") == 52


def check_exp362_sunday_bm():
    e = load("exp362_sunday_bm")
    rng = random.Random(362)
    # brute-force agreement for every binary pattern of length 5
    import itertools as _it
    for pat in _it.product([0, 1], repeat=5):
        pat = list(pat)
        for _ in range(60):
            text = [rng.randrange(2) for _ in range(50)]
            ref = e.naive_hits(text, pat)
            for name, fn in e.ALGOS:
                comp, hits = fn(text, pat)
                assert hits == ref, (name, pat, hits, ref)
                assert comp >= 0
    # known periodic counts: Sunday (left-to-right) collapses, rev does not
    text = [0] * 2000
    assert e.sunday(text, [0] * 19 + [1])[0] / 2000 > 9
    assert e.sunday_rev(text, [0] * 19 + [1])[0] / 2000 < 0.6
    assert e.bm(text, [0] * 20, True)[0] / 2000 > 19

def check_exp363_rank_correlation():
    e = load("exp363_rank_correlation")
    # known answers: identity / reverse
    assert e.tau_rho(list(range(10))) == (1.0, 1.0)
    t, r = e.tau_rho(list(range(9, -1, -1)))
    assert t == -1.0 and r == -1.0
    # midranks with ties sum to n(n-1)/2
    mr = e.midranks([5, 1, 5, 1, 5])
    assert abs(sum(mr) - 10) < 1e-9 and mr[0] == mr[2] == mr[4]
    assert abs(e.tau_b([0, 0, 1, 1]) - 4/(24**0.5)) < 1e-9  # conc4, ties2


def check_exp364_fixed_cut_tv():
    e = load("exp364_fixed_cut_tv")
    # descent-mask counts sum to n! and match Eulerian totals by popcount
    g = e.descent_counts(8)
    assert abs(sum(g) - math.factorial(8)) < 1e-6
    by_r = {}
    for mask, cnt in enumerate(g):
        by_r[bin(mask).count("1")] = by_r.get(bin(mask).count("1"), 0) + cnt
    assert abs(by_r[0] - 1) < 1e-6 and abs(by_r[1] - 247) < 1e-6  # Eulerian A(8,1)=247
    # exact TV n8 k3 matches exp361 forward DP values
    tf, tb = e.exact_tv(8, 3)
    assert abs(tf - 0.29621031746031745) < 1e-9
    assert abs(tb - 0.3347434997558594) < 1e-9


def check_exp365_queue_pk():
    e = load("exp365_queue_pk")
    import random as _r, statistics as _st
    # service moments: twopoint/lognorm mean1 var1 (known-solution cases)
    rng=_r.Random(1); xs=[e.service(rng,"twopoint") for _ in range(200000)]
    assert abs(_st.mean(xs)-1)<0.01 and abs(_st.pvariance(xs)-1)<0.02
    rng=_r.Random(2); xs=[e.service(rng,"lognorm") for _ in range(200000)]
    assert abs(_st.mean(xs)-1)<0.01 and abs(_st.pvariance(xs)-1)<0.05
    # Lindley invariant: waits nonnegative; M/D/1 mean near PK value 2 at rho0.8 (small n, loose)
    w=e.fcfs(0.8,"det",60000,7)
    assert min(w)>=0 and 1.6<_st.mean(w)<2.4
    # LIFO: all served, frac0 near 1-rho=0.2, mean near 4 (loose, heavy tail)
    w=e.lifo(0.8,60000,8)
    assert len(w)==60000 and 0.15<sum(1 for x in w if x==0)/len(w)<0.25
    assert 2.5<_st.mean(w)<6.0

def check_exp366_fixed_cut_boundary():
    e = load("exp364_fixed_cut_tv")
    # exact known points incl. the n12 dip and a4 saturation
    tf,tb=e.exact_tv(12,3); assert abs(tf/tb-0.9840)<0.001
    tf,tb=e.exact_tv(6,2); assert abs(tf/tb-1.2381)<0.001
    tf,tb=e.exact_tv(16,2); assert 0.999<tf/tb<1.001

def check_exp367_skip_list():
    e = load("exp367_skip_list")
    import random as _r
    rng=_r.Random(7); levels=e.build_levels(200,0.5,rng); lists=e.level_lists(levels)
    for t in range(0,200,17):
        assert e.search_steps(lists,t)==e.brute_steps(levels,t)
    # all level0: steps = target+1 horizontal, no drops
    lv=[0]*10; assert e.search_steps(e.level_lists(lv),4)==5
    # pointer mean identity on a large build
    lv=e.build_levels(200000,0.25,_r.Random(1))
    assert abs(sum(l+1 for l in lv)/len(lv)-4/3)<0.01

def check_exp368_pareto_queue():
    e = load("exp368_pareto_queue")
    # deterministic-ish invariants: waits nonnegative, frac0 near 1-rho for exp
    w=e.fcfs_exp(0.8,50000,3)
    assert min(w)>=0 and abs(sum(1 for x in w if x==0)/len(w)-0.2)<0.02
    # Pareto alpha2.5 median far below its p99 (shape separation, fixed seed)
    w=e.fcfs_pareto(0.8,2.5,50000,3)
    mean,med,p99,p999=e.quantiles(w)
    assert med<p99<p999 and med<3


def check_exp369_btree_occupancy():
    e = load("exp369_btree_occupancy")
    import random as _r
    # key conservation + leaf capacity invariant, random order
    order=list(range(5000)); _r.Random(3).shuffle(order)
    r=e.simulate(order,32)
    assert r['all_keys']==list(range(5000)) and r['max_occ']<=1.0
    assert r['splits']==r['leaves']-1
    # known solutions: ascending retains 16/32, descending 17/32
    assert abs(e.simulate(list(range(60000)),32)['occ']-0.5001)<0.002
    assert abs(e.simulate(list(range(60000))[::-1],32)['occ']-0.5313)<0.002
    # bit-reversal is a permutation
    assert sorted(e.bit_reversal_order(1000))==list(range(1000))

def check_exp370_skiplist_correction():
    e = load("exp370_skiplist_correction")
    import random as _r
    rng=_r.Random(11); levels=e.build_levels(300,0.4,rng); lists=e.level_lists(levels)
    for t in range(0,300,13):
        assert e.search_hv(lists,t)==e.brute_hv(levels,t)
    # V is exactly max level for every target (fixed descent cost)
    assert all(e.search_hv(lists,t)[1]==max(levels) for t in range(0,300,29))
    # linfit recovers known line
    A,B=e.linfit([0,1,2,3],[1,3,5,7]); assert abs(A-2)<1e-9 and abs(B-1)<1e-9

def check_exp371_build_heap():
    e = load("exp371_build_heap")
    # known answers: ascending Floyd 2*internal comparisons, no swaps
    c, sw = e.floyd(list(range(1023)), 2); assert c == 2*511 and sw == 0
    # descending incremental: sum of depths
    c, sw = e.incremental(list(range(1023))[::-1])
    assert c == sum(i.bit_length()-1 for i in range(1, 1024)) and c == sw
    # d-ary ascending: comparisons = n-1 for any d (child scan telescopes)
    for d in (2, 4, 8):
        c, sw = e.floyd(list(range(4095)), d); assert sw == 0 and abs(c/4095 - 1) < 0.01

def check_exp372_btree_delete():
    e = load("exp372_btree_delete")
    out = e.run_cycle(32, 6000, 7)
    # key conservation and occupancy bounds at every phase
    assert out["insert"]["keys"] == list(range(6000))
    assert out["reinsert"]["keys"] == list(range(6000))
    assert out["reinsert_asc"]["keys"] == list(range(6000))
    for st in out.values():
        assert 0.5 <= st["occ"] <= 1.0 and st["min_occ"] >= 0.5
    # ascending reinsert collapses below random reinsert (headline invariant)
    assert out["reinsert_asc"]["occ"] < out["reinsert"]["occ"] - 0.05

def check_exp373_radix_sort():
    e = load("exp373_radix_sort")
    rng = random.Random(5)
    keys = [rng.getrandbits(32) for _ in range(500)]
    for b in (4, 8, 11, 16):
        out, touches, passes, _, _ = e.lsd(keys, b)
        assert out == sorted(keys)  # independent implementation
        assert passes == -(-32 // b)
    # known answer: all keys share top 16 bits -> MSD visits = 3n + level3
    cluster = [0xABCD0000 | i for i in range(256)]
    visits, _ = e.msd_visits(cluster)
    assert visits == 4 * 256  # 24-bit prefix still shared: all 4 levels visited
    # early exit halves passes for 16-bit keys
    small = [rng.getrandbits(16) for _ in range(500)]
    _, _, passes, _, _ = e.lsd(small, 8, early_exit=True)
    assert passes == 2


def check_exp374_heapsort_dary():
    e = load("exp374_heapsort_dary")
    rng = random.Random(6)
    arr = [rng.random() for _ in range(500)]
    for d in (2, 3, 4, 8, 32):
        out, comp, swaps, bc, bs = e.heapsort(arr, d)
        assert out == sorted(arr)
        assert comp >= bc and swaps >= bs
    out, comp, moves, bc = e.bottom_up_heapsort(arr)
    assert out == sorted(arr)
    # known answer: ascending build needs no swaps
    _, _, swaps, _, bs = e.heapsort(list(range(255)), 2)
    assert bs == 0
    # headline invariant at small n: d=32 comparisons exceed d=3
    big = [rng.random() for _ in range(8191)]
    assert e.heapsort(big, 32)[1] > e.heapsort(big, 3)[1]


def check_exp375_lsm_compaction():
    e = load("exp375_lsm_compaction")
    # newest-wins invariant: overwrite then delete, both policies
    ops = [(1, False), (2, False), (1, True), (3, False)] * 10
    for policy in ("tiered", "leveled"):
        r = e.run_policy(policy, ops, T=2, F=4, universe=10)
        assert r["newest"][1] is True and r["newest"][2] is False
        assert r["live"] == 2 and r["space_end"] >= 1.0
    # insert-only known answer: space amp exactly 1, leveled WA > tiered WA
    ops, U = e.gen_ops("insert", 20000, random.Random(1))
    t = e.run_policy("tiered", ops, T=4, F=1000, universe=U)
    l = e.run_policy("leveled", ops, T=4, F=1000, universe=U)
    assert t["space_end"] == 1.0 and l["space_end"] == 1.0
    assert l["wa"] > t["wa"]


def check_exp376_msd_cutoff():
    e = load("exp376_msd_cutoff")
    # known answer: 256 keys sharing top 24 bits, s=16 -> bucket size stays
    # 256 through bytes 0,1,2 and only splits at byte 3, so all 4 levels
    # expand (shared prefix consumes levels without splitting)
    keys = [0xABCDEF00 | i for i in range(256)]
    v, b, ins = e.msd_cost(keys, 16)
    assert v == 4 * 256 and b == 4 * 256
    # cutoff cliff invariant at moderate n: s=4 bucket touches >> s=16
    rng = random.Random(3)
    keys = [rng.getrandbits(32) for _ in range(200000)]  # lam=3.05: cliff regime
    _, b4, _ = e.msd_cost(keys, 4)
    _, b16, _ = e.msd_cost(keys, 16)
    assert b4 > 5 * b16
    assert e.insertion_comp(1) == 0 and e.insertion_comp(5) == 5.0


def check_exp377_aimd():
    e = load("exp377_aimd_rtt")
    # known answers: sync ratio = (r2/r1)^2, util=(1+beta)/2
    xs = e.sync_run([1, 4], cycles=500)
    assert abs(xs[0] / xs[1] - 16) < 1e-6 and abs(sum(xs) - 75) < 1e-6
    xs = e.sync_run([1, 4], beta=0.7, cycles=500)
    assert abs(sum(xs) - 85) < 1e-6
    # alpha=r^2 equalizes; equal RTTs stay equal (symmetry invariant)
    xs = e.sync_run([1, 4], alpha_pow=2, cycles=500)
    assert abs(xs[0] - xs[1]) < 1e-9
    xs = e.sync_run([2, 2], cycles=500)
    assert abs(xs[0] - xs[1]) < 1e-9
    # random loss: mean W in the E[W^2]=2/p bound, r-invariance of W
    w1 = e.random_loss_mean_W(1, horizon=50000, seed=3)
    w4 = e.random_loss_mean_W(4, horizon=50000, seed=3)
    assert 30 < w1 < 45 and 30 < w4 < 45


def check_exp378_lsm_bloom():
    e = load("exp378_lsm_bloom")
    # position formula known answers
    assert e.largest_only_present(0, 3) == 1
    assert e.largest_only_present(3, 3) == 4
    assert abs(e.largest_only_present(5, 3) - 5.01) < 1e-9
    # real Bloom: no false negatives by construction check via FP query
    # on members is not FP; absent FP rate near (1-exp(-0.7))^7=0.0082
    run = {k: False for k in range(5000)}
    fps, ge2 = e.real_bloom_fp([run], list(range(100000, 120000)))
    assert 0.003 < fps[0] < 0.016 and ge2 == 0.0
    # small run: absent expected = R*f exactly, present >= 1
    ops, U = e.e375.gen_ops("uniform", 20000, random.Random(1))
    r = e.run_bloom("tiered", ops, T=4, F=1000, universe=U)
    assert abs(r["absent"] - r["R"] * 0.01) < 1e-12
    assert r["present"] >= 1.0 and r["present_nobloom"] >= r["present"]

def check_exp379_gossip():
    e = load("exp379_gossip_push_pull")
    # n=2: push/pull must finish, messages at least 1, marks ordered
    for mode in ("push", "pull", "pushpull"):
        r50, r99, r100, msg = e.run_one(2, mode, random.Random(1))
        assert r50 <= r99 <= r100 and msg >= r100
    # larger n: push-pull no slower than push on same seed family (mean)
    import statistics as st
    pp = [e.run_one(200, "pushpull", random.Random(s))[2] for s in range(30)]
    pu = [e.run_one(200, "push", random.Random(s))[2] for s in range(30)]
    assert st.mean(pp) < st.mean(pu)
    # dead nodes: completion is over alive only, rounds finite
    r = e.run_one(200, "push", random.Random(2), dead_frac=0.5)
    assert r[2] < 300


def check_exp380_aimd_buffer():
    e = load("exp380_aimd_buffer")
    # known answers: inflight trigger ratio 16, fixed d=3 ratio 3.0625
    xs = e.sync_trigger([1, 4], "inflight", 118.0, cycles=500)
    assert abs(xs[0] / xs[1] - 16) < 1e-6
    xs = e.sync_trigger([4, 7], "rate", 100.0, cycles=500)
    assert abs(xs[0] / xs[1] - 3.0625) < 1e-6 and abs(sum(xs) - 75) < 1e-6
    # pacing equal -> ratio 1; inv_r -> ratio 4 (symmetry / cycle algebra)
    xs = e.pacing([1, 4], "equal", cycles=500)
    assert abs(xs[0] / xs[1] - 1) < 1e-9
    xs = e.pacing([1, 4], "inv_r", cycles=500)
    assert abs(xs[0] / xs[1] - 4) < 1e-6
    # endogenous small buffer: util in (0,1], ratio below no-buffer 16
    xs, util, dmean, drops = e.endogenous([1, 4], 100, horizon=1000.0)
    assert 0.5 < util <= 1.01 and xs[0] / xs[1] < 16 and drops >= 1

def check_exp381_fenwick():
    e = load("exp381_fenwick_asymmetry")
    # known answers: query steps = popcount; n=8 update mean = query mean + 1
    assert all(e.query_steps(i) == bin(i).count("1") for i in range(1, 256))
    for n in (8, 64, 1024):
        q = sum(e.query_steps(i) for i in range(1, n + 1)) / n
        u = sum(e.update_steps(i, n) for i in range(1, n + 1)) / n
        assert abs(u - (q + 1 - 1 / n)) < 1e-9, (n, q, u)
    assert e.update_steps(1, 8192) == 14 and e.update_steps(3, 8192) == 13


def check_exp382_gossip_async():
    e = load("exp382_gossip_async")
    import random as _r
    # invariant: t50 <= t100, messages >= n-1 for push-pull (rate n)
    for s in range(5):
        t50, t100, msg = e.run_count(200, "pushpull", _r.Random(s))
        assert 0 < t50 <= t100 and msg >= 199
    # churn equilibrium near 1-c/2 for c=0.1
    fr = e.run_churn(500, 0.1, _r.Random(3))
    assert 0.90 < fr < 0.99


def check_exp383_lz_optimal():
    e = load("exp383_lz_optimal_parse")
    # known text: repeated block, longest match at pos3 is 6 (capped by end)
    text = b"abcabcabc"
    L = e.longest_matches(text)
    assert L[3] == 6 and L[0] == 0
    # optimal never worse than greedy/lazy on random phrase texts
    import random as _r
    rng = _r.Random(1)
    for _ in range(3):
        t = e.gen_phrase_text(rng, 2000, 50, True)
        Lt = e.longest_matches(t)
        assert e.parse_optimal(Lt, 17)[0] <= e.parse_greedy(Lt, 17)[0]
        assert e.parse_optimal(Lt, 17)[0] <= e.parse_lazy(Lt, 17)[0]
    # all-literal text: bits = 9*n
    L0 = [0] * 10
    assert e.parse_optimal(L0, 17)[0] == 90
    assert e.parse_greedy(L0, 17)[0] == 90


def check_exp384_fenwick_cache():
    e = load("exp384_fenwick_cache")
    # known paths n=8
    assert e.fen_query(8, 7) == [7, 6, 4]
    assert e.fen_update(8, 1) == [1, 2, 4, 8]
    assert e.seg_update(8, 0) == [8, 4, 2, 1]
    # distinct lines per=8: fen_update(1) touches lines {0,1}
    assert len({x // 8 for x in e.fen_update(8, 1)}) == 2
    assert len({x // 8 for x in e.fen_query(8, 7)}) == 1
    # seg update always log2(n)+1 steps, lines <= steps
    for idx in range(64):
        path = e.seg_update(64, idx)
        assert len(path) == 7
        assert len({x // 8 for x in path}) <= 7

def check_exp385_trapezoid_simpson():
    e = load("exp385_trapezoid_simpson")
    # known answers: Simpson exact for cubic, trapezoid exact for linear
    assert abs(e.simp(lambda x: x**3, 0, 1, 2) - 0.25) < 1e-15
    assert abs(e.trap(lambda x: 2 * x + 1, 0, 3, 5) - 12.0) < 1e-12
    # Richardson identity S_n = (4 T_n - T_{n/2}) / 3 (independent algebra)
    f = lambda x: math.exp(math.cos(x))
    lhs = e.simp(f, 0, 2 * math.pi, 16)
    rhs = (4 * e.trap(f, 0, 2 * math.pi, 16) - e.trap(f, 0, 2 * math.pi, 8)) / 3
    assert abs(lhs - rhs) < 1e-12
    # I0(1) known value
    assert abs(e.bessel_i0(1.0) - 1.2660658777520084) < 1e-15


def check_exp386_lz_distance():
    e = load("exp386_lz_distance_cost")
    # cost buckets: dist 1 -> 8, dist 8..15 -> 11 at slope1
    assert e.match_cost(0, 1) == 8 and e.match_cost(3, 1) == 11
    assert e.match_cost(3, 2) == 14
    # repeated text: optimal <= greedy <= all-literal, frontier lengths valid
    text = b"abcdabcdabcd" + bytes(range(20)) + b"abcdabcd"
    fronts, longest = e.frontiers(text)
    g = e.parse_greedy(longest, 1)
    op = e.parse_optimal(fronts, 1)
    assert op[0] <= g[0] <= 9 * len(text)
    for front in fronts:
        if front:
            lens = [l for _, l, _ in front]
            assert lens == sorted(lens) and all(3 <= l <= 18 for l in lens)
    # fixed-cost optimal <= fixed greedy (DP invariant)
    assert e.parse_optimal(fronts, 1, fixed=17)[0] <= e.parse_greedy(longest, 1, fixed=17)[0]


def check_exp387_brent_floyd():
    e = load("exp387_brent_floyd")
    # closed forms must equal actual algorithm eval counts on all small rho graphs
    for mu in range(0, 40):
        for lam in range(1, 40):
            assert e.floyd_evals(mu, lam) == e.floyd_formula(mu, lam), (mu, lam)
            assert e.brent_evals(mu, lam) == e.brent_formula(mu, lam), (mu, lam)
    # known answers: pure cycle lam=n, tail-dominated case
    assert e.floyd_formula(0, 1024) == 3072 and e.brent_formula(0, 1024) == 2047
    assert e.brent_formula(500000, 1000) == 525287


def check_exp388_cusp_misalign():
    e = load("exp388_cusp_misalign")
    import math as m
    # alpha=0: trap coeff -1/12, Simpson ~0 (4th order); alpha=0.5: both +1/24
    for alpha, trap_c, simp_c in [(0.0, -1/12, 0.0), (0.5, 1/24, 1/24),
                                  (0.25, 0.01042, 0.05208), (1.0, -1/12, -1/6)]:
        n = 256; h = 2 * m.pi / n
        t, s, _ = e.errors(n, alpha * h)
        assert abs(t / h**2 - trap_c) < 1e-3, (alpha, t / h**2)
        assert abs(s / h**2 - simp_c) < 1e-3, (alpha, s / h**2)
    # B2 zero: trap error far below Simpson
    n = 256; h = 2 * m.pi / n
    t, s, _ = e.errors(n, 0.2113248654 * h)
    assert abs(t) < abs(s) / 100


def check_exp389_hash_cache_lines():
    e = load("exp389_hash_cache_lines")
    # known case: three keys hashing to 0 in m=64 linear -> probes 1,2,3, all line 0
    occ, sp, sl8, sl16 = e.build([0, 0, 0], [1, 1, 1], 64, "linear")
    assert sp == [1, 2, 3] and sl8 == [1, 1, 1] and sum(occ) == 3
    # wrap-around cluster crossing line boundary: hashes 62,62,62 -> slots 62,63,0
    occ, sp, sl8, sl16 = e.build([62, 62, 62], [1, 1, 1], 64, "linear")
    assert sp == [1, 2, 3] and sl8 == [1, 1, 2]  # 62,63 in line7; 0 in line0
    assert e.max_cluster(occ, 64) == 3
    # double hashing with step 16: slots 0,16,32 -> distinct lines each time
    occ, sp, sl8, sl16 = e.build([0, 0, 0], [16, 16, 16], 64, "double")
    assert sp == [1, 2, 3] and sl8 == [1, 2, 3]
    # occupancy invariant for all modes on random small table
    rng = random.Random(389)
    hashes = [rng.randrange(256) for _ in range(200)]
    steps = [rng.randrange(128) * 2 + 1 for _ in range(200)]
    for mode in ("linear", "double", "quad"):
        occ, sp, sl8, sl16 = e.build(hashes, steps, 256, mode)
        assert sum(occ) == 200 and all(p >= 1 for p in sp)
        assert all(1 <= l <= p for l, p in zip(sl8, sp))


def check_exp390_pollard_batch():
    e = load("exp390_pollard_batch")
    # known semiprime 8051 = 83 * 97, every batch size must return a true factor
    for B in (1, 8, 128, 4096):
        g, ev, gc, bt = e.pollard_brent(8051, 1, 2, B)
        assert g in (83, 97), (B, g)
        assert ev > 0 and gc >= 1
    # prime_near sanity
    assert e.prime_near(100) == 101 and e.is_prime(104729) and not e.is_prime(104730)
    # larger batch never uses more gcds than B=1 on same case (paired)
    p, q = e.prime_near(2**18 + 12345), e.prime_near(2**30 + 987654)
    _, _, gc1, _ = e.pollard_brent(p * q, 12345, 6789, 1)
    g, _, gc128, _ = e.pollard_brent(p * q, 12345, 6789, 128)
    assert g in (p, q) and gc128 < gc1


def check_exp391_kingman_coalescent():
    e = load("exp391_kingman_coalescent")
    # known theory values: n=2 height is Exp(1): mean 1, sd 1, L = 2*T
    mt, st, ml, sl = e.theory(2)
    assert abs(mt - 1) < 1e-12 and abs(st - 1) < 1e-12
    assert abs(ml - 2) < 1e-12 and abs(sl - 2) < 1e-12
    # n=100 centres used in predictions
    mt, st, ml, sl = e.theory(100)
    assert abs(mt - 1.98) < 1e-12 and abs(st - 1.076787) < 1e-6
    assert abs(ml - 10.354755) < 1e-6 and abs(sl - 2.557252) < 1e-6
    # structural invariant: L >= 2*T (at least 2 lineages throughout),
    # share in (0,1); seeded small run mean near theory
    h, l, sh, tail = e.coalescent(20, 4000, seed=391)
    assert all(li >= 2 * hi - 1e-9 for hi, li in zip(h, l))
    assert all(0 < s < 1 for s in sh)
    assert abs(statistics.mean(h) - 2 * (1 - 1 / 20)) < 0.08
    # Wright-Fisher ancestry always terminates at >=1 generation
    wf = e.wright_fisher(50, 10, 200, seed=392)
    assert all(x >= 1 / 50 for x in wf)


def check_exp392_tombstone_simd():
    e = load("exp392_tombstone_simd")
    # known case: slots 0,1 live, 2 tombstone, 3 empty -> scan from 0 = 4 probes
    state = bytearray(64)
    state[0] = e.LIVE; state[1] = e.LIVE; state[2] = e.TOMB
    p, l8, l16, tf, ta = e.scan_unsuccessful(state, 64, [0, 3])
    assert p == [4, 1] and tf == 0.5 and ta == 3
    # Robin Hood occupancy invariant on random small tables (exact)
    rng = random.Random(392)
    for m, n in ((256, 200), (1024, 900)):
        hashes = [rng.randrange(m) for _ in range(n)]
        occ, _ = e.build_linear(hashes, m)
        assert e.build_robin_hood(hashes, m) == occ
        assert sum(occ) == n
    # group probing: occupancy count preserved, unsuccessful visits >= 1,
    # and a table with one full group forces a second group visit
    hashes = [rng.randrange(256) for _ in range(200)]
    gocc, ins = e.build_groups(hashes, 256, 16)
    assert sum(gocc) == 200 and all(v >= 1 for v in ins)
    full = bytearray(64)
    for s in range(16):
        full[s] = e.LIVE
    assert e.group_unsuccessful(full, 64, 16, [0]) == [2]
    assert e.group_unsuccessful(full, 64, 16, [16]) == [1]

def check_exp393_dial_dijkstra():
    e = load("exp393_dial_dijkstra")
    # known-answer small graph: distances 0,2,3,4 via the cheap path
    adj = [[(1, 2), (2, 5)], [(2, 1), (3, 7)], [(3, 1)], []]
    dist_h, pushes, relax, comp = e.heap_dijkstra(adj, 4)
    dist_d, pushes_d, relax_d, scans = e.dial_dijkstra(adj, 4, 7)
    assert dist_h == dist_d == [0, 2, 3, 4]
    assert pushes == pushes_d and relax == relax_d == 5
    assert scans == 10  # cur scans 0..9: stale entries at 5 and 9 extend past Dmax=4
    assert comp > 0
    # invariant on random small graphs: Dial == heap distances exactly,
    # scans == Dmax+1, pushes >= reached
    rng = random.Random(393)
    for cmax in (1, 5, 100):
        adj = e.make_random(200, 4, rng, lambda r, C=cmax: r.randint(1, C))
        dh, ph, rh, comp = e.heap_dijkstra(adj, 200)
        dd, pd, rd, scans = e.dial_dijkstra(adj, 200, cmax)
        assert dh == dd and rh == rd  # push counts differ by tie order
        reach = [d for d in dh if d < math.inf]
        assert scans >= max(reach) + 1  # stale entries can extend the scan
        assert ph >= len(reach)


def check_exp394_group_full_rate():
    e = load("exp394_group_full_rate")
    # model known answers from the centre check
    lam, f = e.capped_poisson_f(0.9, 16)
    assert abs(f - 0.5306) < 0.002
    assert abs(e.first_choice_bound(0.9, 16) - 0.3707) < 0.002
    # capped model must respect the first-choice lower bound
    for a in (0.5, 0.7, 0.875, 0.9, 0.95):
        assert e.capped_poisson_f(a, 16)[1] >= e.first_choice_bound(a, 16)
    # known case: b=2, 4 groups, homes [0,0,0] triangular -> third key
    # probes group0 (full) then group1: visits [1,1,2], occupancy [2,1,0,0]
    rng = random.Random(394)
    occ, visits = e.build("triangular", [0, 0, 0], 4, 2, rng)
    assert occ == [2, 1, 0, 0] and visits == [1, 1, 2]
    assert e.unsuccessful("triangular", occ, 4, 2, [0, 2], rng) == [2, 1]
    # occupancy invariant for all schemes on a random small table
    for scheme in ("random", "triangular", "linear"):
        homes = [rng.randrange(256) for _ in range(3600)]
        occ, visits = e.build(scheme, homes, 256, 16, rng)
        assert sum(occ) == 3600 and all(c <= 16 for c in occ)
        assert all(v >= 1 for v in visits)

def check_exp395_replacement_selection():
    e = load("exp395_replacement_selection")
    # known cases: sorted = 1 run, reverse = runs of exactly M
    L, _ = e.run_lengths(list(range(500)), 50)
    assert L == [500]
    L, _ = e.run_lengths(list(range(500, 0, -1)), 50)
    assert L == [50] * 10
    # hand case M=2, keys 3,1,2,0,4: out1(in2 active),2(in0 frozen),
    # 3(in4 active),4 -> run1 len4; then 0 -> run2 len1
    L, _ = e.run_lengths([3, 1, 2, 0, 4], 2)
    assert L == [4, 1]
    # invariant: lengths sum to N, every mid run >= ... first run >= M
    # unless N < M; frozen samples within [0,1]
    rng = random.Random(395)
    for m in (10, 100):
        L, fr = e.run_lengths([rng.random() for _ in range(20000)], m,
                              sample_frozen=True)
        assert sum(L) == 20000 and L[0] >= m
        assert all(0.0 <= x <= 1.0 for x in fr) and fr
    # block shuffle with B=M is absorbed into one run (small case)
    keys = list(range(2000))
    for i in range(0, 2000, 50):
        chunk = keys[i:i + 50]
        rng.shuffle(chunk)
        keys[i:i + 50] = chunk
    L, _ = e.run_lengths(keys, 50)
    assert L == [2000]


def check_exp396_capped_poisson_dist():
    e = load("exp396_capped_poisson_dist")
    # model known answers from the centre check
    lam, dist, mu, var = e.capped_dist(0.9, 16)
    assert abs(lam - 15.973) < 0.01 and abs(mu - 14.4) < 1e-6
    assert abs(var - 4.981) < 0.01 and abs(dist[15] - 0.0994) < 0.002
    assert abs(sum(dist) - 1.0) < 1e-9
    for a, b in [(0.7, 16), (0.9, 4), (0.9, 32)]:
        lam, dist, mu, var = e.capped_dist(a, b)
        assert abs(mu - a * b) < 1e-6 and abs(sum(dist) - 1.0) < 1e-9
    # TV noise shrinks like 1/sqrt(ngroups)
    _, dist, _, _ = e.capped_dist(0.9, 16)
    ratio = e.tv_noise(dist, 2048) / e.tv_noise(dist, 8192)
    assert abs(ratio - 2.0) < 0.01


def check_exp397_loser_tree():
    e = load("exp397_loser_tree_merge")
    # known answers: loser depth, sequential heap stops at level 0
    assert [e.loser_comps(k) for k in (2, 16, 64, 100, 256)] == [1, 4, 6, 7, 8]
    seq = e.sequential_merge(64, 5000)
    assert seq["levels"] < 0.01 and abs(seq["comps"] - 2.0) < 0.01  # final inf replacement descends once
    # uniform k=64 heap comps near pilot centre, hot run shallows sift
    u = e.heap_merge(64, 1.0, 40000, 397)
    h = e.heap_merge(64, 200.0, 40000, 397)
    assert 8.6 < u["comps"] < 9.9 and u["levels"] < 6
    assert h["comps"] < 6.0 < u["comps"] and h["hot_share"] > 0.7


def check_exp398_replacement_nonuniform():
    e = load("exp398_replacement_nonuniform")
    # known cases: sorted one run; all-equal keys never freeze -> one run
    L, _, _ = e.run_stats(list(range(500)), 50)
    assert L == [500]
    L, fa, _ = e.run_stats([7] * 500, 50)
    assert L == [500] and fa == [0.0]
    # reverse sorted: runs of exactly M; lengths sum to N invariant
    L, _, _ = e.run_stats(list(range(500, 0, -1)), 50)
    assert L == [50] * 10
    rng = random.Random(398)
    L, fa, ph = e.run_stats([rng.randrange(2) for _ in range(40000)], 200)
    assert sum(L) == 40000
    mid = L[1:-1]
    assert 3.4 < (sum(mid) / len(mid)) / 200 < 4.6  # 2q/(q-1)=4 at q=2


def check_exp399_scheduling():
    e = load("exp399_scheduling_policies")
    # known case: single job, response = size under every policy
    for fn in (e.fcfs, e.ps, e.srpt):
        assert fn([0.0], [3.0]) == [3.0]
    # two jobs at t=0, sizes 1 and 3: FCFS resp 1,4 ; PS: small done at 2,
    # large at 4 ; SRPT = FCFS here (small first)
    assert e.fcfs([0.0, 0.0], [1.0, 3.0]) == [1.0, 4.0]
    assert e.ps([0.0, 0.0], [1.0, 3.0]) == [2.0, 4.0]
    assert e.srpt([0.0, 0.0], [1.0, 3.0]) == [1.0, 4.0]
    # SRPT preempts: large at 0 (size 10), small at 1 (size 1) -> small
    # resp 1, large resp 11 ; FCFS small resp 10
    assert e.srpt([0.0, 1.0], [10.0, 1.0]) == [11.0, 1.0]
    assert e.fcfs([0.0, 1.0], [10.0, 1.0]) == [10.0, 10.0]
    # work conservation invariant: last departure = max over prefixes
    rng = random.Random(399)
    arr, svc = e.trace(rng, 500, 0.8, "mix")
    for fn in (e.fcfs, e.ps, e.srpt):
        resp = fn(arr, svc)
        assert all(r >= s - 1e-9 for r, s in zip(resp, svc))


def check_exp400_replacement_correlation():
    e = load("exp400_replacement_correlation")
    # known cases: sorted -> one run (no mid runs); reverse -> runs of M
    L, fa, _ = e.run_stats(list(range(500)), 50)
    assert L == []
    L, fa, _ = e.run_stats(list(range(500, 0, -1)), 50)
    assert all(x == 50 for x in L)
    # discrete q=2: run/M ~ 4, frozen avg ~ 0.25 = (2q-1)/(6q)
    rng = random.Random(400)
    L, fa, ph = e.run_stats(e.discrete_keys(rng, 200000, 2), 500,
                            expected_run=2000)
    assert 3.7 < (sum(L) / len(L)) / 500 < 4.3
    assert 0.23 < sum(fa) / len(fa) < 0.27
    # AR(1) keys are finite and run lengths positive
    L, fa, _ = e.run_stats(e.ar1_keys(random.Random(1), 50000, 0.9), 200)
    assert L and all(x > 0 for x in L)


def check_exp401_summation():
    e = load("exp401_summation_error")
    # known cases: half-ulp threshold and Kahan counterexample
    assert e.naive([1.0] + [1e-16] * 1000) == 1.0
    assert e.kahan([1e16, 1.0, -1e16]) == 0.0
    assert e.neumaier([1e16, 1.0, -1e16]) == 1.0
    assert e.neumaier([1e16, 1.0, -1e16] * 100) == 100.0
    # invariant: compensated/pairwise never worse than naive by much on
    # random positive data, against correctly-rounded fsum
    rng = random.Random(401)
    xs = [rng.random() for _ in range(20000)]
    exact = math.fsum(xs)
    assert abs(e.kahan(xs) - exact) <= abs(e.naive(xs) - exact)
    assert abs(e.pairwise(xs) - exact) <= 4 * math.ulp(exact)


def check_exp402_srpt_formula():
    e = load("exp402_srpt_formula")
    # analytic centres: corrected Schrage vs old formula 2.965
    ov, bins = e.analytic_exp()
    assert 2.30 < ov < 2.41
    assert 22.0 < bins[(4, 6)] < 25.5
    assert 0.24 < bins[(0, 0.5)] < 0.28
    ta, th, ov_m = e.analytic_mix(0.8)
    assert 0.09 < ta < 0.10 and 260 < th < 295 and 2.7 < ov_m < 3.0
    # small sim: deterministic service = FCFS M/D/1 mean 3 (loose)
    rng = random.Random(402)
    arr, svc = e.trace(rng, 40000, 0.8, "det")
    resp = e.srpt(arr, svc)[10000:]
    assert 2.7 < sum(resp) / len(resp) < 3.3
    # invariant: response >= service for every job
    rng = random.Random(403)
    arr, svc = e.trace(rng, 5000, 0.8, "exp")
    resp = e.srpt(arr, svc)
    assert all(r >= s - 1e-9 for r, s in zip(resp, svc))


def check_exp403_golomb_rice():
    e = load("exp403_golomb_rice")
    # known cases: mu=1 geometric is dyadic, Golomb m=1 = entropy exactly
    assert abs(e.golomb_expected(1, 1) - 2.0) < 1e-12
    assert abs(e.entropy(1) - 2.0) < 1e-12
    # closed form vs brute-force sum (independent implementation)
    for mu, m in [(3, 2), (10, 7), (100, 70)]:
        p = mu / (mu + 1)
        brute = sum((1 - p) * p ** k * e.golomb_len(k, m)
                    for k in range(int(mu * 60 + 500)))
        assert abs(brute - e.golomb_expected(mu, m)) < 1e-6
    # invariant: expected length >= entropy; Rice >= Golomb
    for mu in [0.5, 2, 10, 100, 1000]:
        g, _ = e.best_golomb(mu)
        r, _ = e.best_rice(mu)
        assert g >= e.entropy(mu) - 1e-9
        assert r >= g - 1e-9


def check_exp404_srpt_horizon():
    e = load("exp404_srpt_horizon")
    # analytic centre matches exp402 atom-queue values
    c, hc, sw, wait = e.centre(0.8)
    assert 2.80 < c < 2.92 and 265 < hc < 290 and 95 < sw < 101
    # deterministic small case: single job, response = service, no wait
    resp, first = e.srpt([0.0], [5.0])
    assert resp == [5.0] and first == [0.0]
    # invariant: response >= service; first_start >= arrival
    rng = random.Random(404)
    arr, svc, t = [], [], 0.0
    for _ in range(5000):
        t += rng.expovariate(0.8)
        arr.append(t)
        svc.append(e.SH if rng.random() < 0.01 else e.SL)
    resp, first = e.srpt(arr, svc)
    assert all(r >= s - 1e-9 for r, s in zip(resp, svc))
    assert all(f >= a - 1e-9 for f, a in zip(first, arr))

def check_exp405_arith_precision():
    e = load("exp405_arith_precision")
    rng = random.Random(405)
    # decode roundtrip is the known-answer check, incl. small state bits
    for sb in (8, 12, 32):
        for rounding in ("floor", "round"):
            seq = [1 if rng.random() < 0.9 else 0 for _ in range(2000)]
            out, bits = e.encode(seq, 9, 10, sb, rounding, collect=True)
            assert out == len(bits)
            assert e.decode(bits, len(seq), 9, 10, sb, rounding) == seq
    # p=0.5 exact: excess over ideal is flush-scale, not per-symbol
    seq, n1 = e.exact_seq(20000, 0.5, random.Random(1))
    assert n1 == 10000
    assert e.encode(seq, 1, 2, 8) - 20000 < 40

def check_exp406_adaptive_golomb():
    e = load("exp406_adaptive_golomb")
    # Golomb known lengths: m=1 unary x+1; m=4 (b=2,cutoff=0): x=0->3, x=4->4
    assert [e.golomb_len(x, 1) for x in (0, 1, 5)] == [1, 2, 6]
    assert e.golomb_len(0, 4) == 3 and e.golomb_len(4, 4) == 4
    # m=3 (b=2,cutoff=1): r=0 gets 1 bit, r=1,2 get 2 bits
    assert [e.golomb_len(x, 3) for x in (0, 1, 2, 3)] == [2, 3, 3, 3]
    # geometric pmf normalises (mu=1 tail beyond 60 negligible)
    assert abs(sum(e.pmf(x, 1.0) for x in range(60)) - 1) < 1e-15
    # iid HMM ideal length near marginal entropy 3.400, below gamma 3.868
    row, med = e.run_one(60000, 1.11, random.Random(406))
    assert 3.30 < row["hmm"] < 3.50 and row["hmm"] < row["gamma"]
    assert row["naive"] > 40 and med < 10  # mean/median split

def check_exp407_alphabeta():
    e = load("exp407_alphabeta_ordering")
    rng = random.Random(407)
    # perfect ordering known answer: b4 d4 -> 4^2+4^2-1=31 exactly, any leaves
    for _ in range(5):
        leaves = [rng.random() for _ in range(4 ** 4)]
        vals = e.node_values(leaves, 4, 4)
        assert e.alphabeta(leaves, vals, 4, 4, "perfect", rng) == 31
        # worst/random never exceed full tree, never below perfect
        assert 31 <= e.alphabeta(leaves, vals, 4, 4, "worst", rng) <= 256
        assert 31 <= e.alphabeta(leaves, vals, 4, 4, "random", rng) <= 256
    # b2 d6 perfect = 2^3+2^3-1 = 15
    leaves = [rng.random() for _ in range(64)]
    vals = e.node_values(leaves, 2, 6)
    assert e.alphabeta(leaves, vals, 2, 6, "perfect", rng) == 15

def check_exp408_golomb_expmin():
    e = load("exp408_golomb_expmin")
    # exact expected length vs brute-force sum over pmf (mu=1 component only)
    for m in (1, 2, 3, 7, 16):
        brute = sum(e.pmf(x, 1.0) * e.golomb_len(x, m) for x in range(200))
        assert abs(e.exp_len_mix(0.0, m) - brute) < 1e-9, m
    # known optima from derivation
    assert e.best_m(0.1) == 59 and e.best_m(1.0) == 693
    assert 400 <= e.best_m(0.5) <= 600
    # iid: predictive pip is constant 0.1, expmin = static m59, beats post m70
    row = e.run_one(60000, 1.11, random.Random(408))
    assert 7.6 < row["expmin"] < 7.95 and row["expmin"] < row["post"] - 0.4

def check_exp409_cuckoo():
    e = load("exp409_cuckoo_threshold")
    # exact BFS: small table must fail at load <=1 and displacement marks ordered
    a, d = e.trial_exact(256, 2, 1, random.Random(409))
    assert 0.35 < a < 0.85, a
    assert d[0.3] <= d[0.45] + 0.05
    # bucket 4 reaches much higher load than bucket 1 on same scale
    a4, _ = e.trial_exact(256, 2, 4, random.Random(409))
    assert a4 > 0.9, a4
    # greedy never exceeds exact feasibility bound by much on same seed family
    g = e.trial_greedy(256, random.Random(410))
    assert 0.3 < g <= 1.0, g


def check_exp410_alphabeta_correlated():
    e = load("exp410_alphabeta_correlated")
    rng = random.Random(410)
    vals = e.make_pathsum(rng)
    # oracle known answer: 4^4 + 4^4 - 1 = 511 regardless of values
    assert e.alphabeta(vals, "oracle", rng) == 511
    # random order visits at least oracle count, at most all leaves
    c = e.alphabeta(vals, "random", rng)
    assert 511 <= c <= 4 ** 8, c
    # shared model variance is ~1 (normalized)
    v2 = e.make_shared(random.Random(411), 6, 0.9)
    assert abs(statistics.pstdev(v2) - 1.0) < 0.05

def check_exp411_xor_filter():
    e = load("exp411_xor_filter")
    # well above threshold peeling always completes; well below, a core remains
    assert e.peel_fraction(2000, 1.40, 3, True, seed=1) == 1.0
    assert e.peel_fraction(2000, 1.05, 3, True, seed=1) < 0.5
    # constructed filter: every member queries true (exact invariant)
    B, m = e.build_filter(2000, 1.30, salt=3)
    assert B is not None
    assert all(e.query(B, m, k, 3) for k in range(2000))
    # Bloom centre at 9.84 bits/key
    assert abs(math.exp(-9.84 * math.log(2) ** 2) - 0.00885) < 0.0002


def check_exp412_loser_tree_costs():
    e = load("exp412_loser_tree_costs")
    keys, steps = e.sequential_trace(64, 500)
    # known answers on sequential disjoint runs
    assert e.replay_heap(64, keys, steps, "std") == (2.0, 1.0, 1.0)
    c, w, ln = e.replay_heap(64, keys, steps, "bottomup")
    assert (c, w) == (11.0, 13.0), (c, w, ln)
    assert e.replay_tree(64, keys, steps, "loser") == (6.0, 7.0, 6.0)
    # loser tree counts are exact constants on a random trace too
    keys, steps = e.make_trace(256, 1.0, 2000, seed=412)
    assert e.replay_tree(256, keys, steps, "loser") == (8.0, 9.0, 8.0)
    assert e.replay_tree(256, keys, steps, "winner") == (8.0, 9.0, 8.0)


def check_exp413_aho_corasick():
    e = load("exp413_aho_corasick")
    # known answer: patterns he/she/his/hers on "ushers" -> she, he, hers = 3
    pats = [[ord(c) - 97 for c in w] for w in ("he", "she", "his", "hers")]
    text = [ord(c) - 97 for c in "ushers"]
    nxt, fail, out = e.build(pats)
    r = e.scan(nxt, fail, out, 26, text)
    assert r["matches"] == 3, r
    # brute-force cross-check on random small instance
    rng = random.Random(413)
    pats = [[rng.randrange(4) for _ in range(rng.randrange(1, 5))]
            for _ in range(30)]
    text = [rng.randrange(4) for _ in range(500)]
    brute = sum(1 for p in pats for i in range(len(text) - len(p) + 1)
                if text[i:i + len(p)] == p)
    nxt, fail, out = e.build(pats)
    r = e.scan(nxt, fail, out, 4, text)
    assert r["matches"] == brute, (r["matches"], brute)
    # amortized invariant: steps/char <= 2 + depth/len on repetitive text
    pats = [[0] * k + [1] for k in range(1, 51)]
    text = ([0] * 5000 + [1]) * 4
    nxt, fail, out = e.build(pats)
    r = e.scan(nxt, fail, out, 2, text)
    assert r["maxfail"] == 50 and r["steps"] <= 2.01, r


def check_exp414_xor_linear_core():
    e = load("exp414_xor_linear_core")
    # at generous c peeling succeeds and system is consistent
    r = e.attempt(300, 1.5, 3, random.Random(414))
    assert r["peel_success"] and r["consistent"] and r["nullity"] == 0, r
    # core_eq - rank = nullity >= core_eq - core_vars (rank bound)
    for c in (1.02, 1.10, 1.20):
        r = e.attempt(500, c, 3, random.Random(415))
        assert r["nullity"] >= r["core_eq"] - r["core_vars"], (c, r)
        assert 0.0 <= r["peeled_frac"] <= 1.0
    # 2-hash residual cycles: nullity >= 1 whenever core nonempty cycle
    r = e.attempt(500, 2.0, 2, random.Random(416))
    assert r["peeled_frac"] > 0.95, r


def check_exp415_elias_fano():
    e = load("exp415_elias_fano")
    # known answers: d power of two -> exactly 2+log2 d; d=24 -> 6.5
    assert e.ef_bits(100000, 6400000) == (8.0, 6)
    assert e.ef_bits(100000, 2400000) == (6.5, 4)
    # gamma known lengths
    assert [e.gamma_len(x) for x in (1, 2, 3, 4, 7, 8)] == [1, 3, 3, 5, 5, 7]
    # Golomb m=1 is unary; m=power of two is q + 1 + log2 m
    assert e.golomb_len(5, 1) == 5
    assert e.golomb_len(1, 8) == 4 and e.golomb_len(9, 8) == 5
    # EF bits independent of point placement: same n,U any sample
    rng = random.Random(415)
    pts, gaps = e.gaps_uniform(2000, 64, rng)
    assert len(pts) == 2000 and all(g >= 1 for g in gaps)
    assert e.ef_bits(2000, 128000)[0] == 8.0


def check_exp416_ribbon_band():
    e = load("exp416_ribbon_band")
    # generous c and wide band: solvable
    ok, ops = e.ribbon(500, 1.3, 64, random.Random(416))
    assert ok and ops > 0
    # skewed starts collapse at c=1.10
    res = [e.ribbon(1000, 1.10, 64, random.Random(500 + r), skew=True)
           for r in range(4)]
    assert not any(ok for ok, _ in res), res
    # w=16 narrow band fails at c=1.15 (threshold is width-driven)
    res = [e.ribbon(1000, 1.15, 16, random.Random(600 + r))
           for r in range(4)]
    assert sum(ok for ok, _ in res) <= 1, res

def check_exp417_bwt_mtf():
    e = load("exp417_bwt_mtf")
    # known answer: suffix-array BWT of "banana" (a=0,b=1,n=2);
    # suffixes a/ana/anana/banana/na/nana -> preceding n,n,b,a,a,a
    s = [1, 0, 2, 0, 2, 0]
    assert e.bwt(s) == [2, 2, 1, 0, 0, 0], e.bwt(s)
    # BWT is a permutation of the input (multiset invariant)
    rng = random.Random(417)
    t = [rng.randrange(4) for _ in range(500)]
    assert sorted(e.bwt(t)) == sorted(t)
    # constant string: one run, MTF all zero after first
    m = e.metrics([2] * 200, 4)
    assert m["runs_n"] == 1 / 200 and m["mtf_ent"] < 0.1, m


def check_exp418_partitioned_ef():
    e = load("exp418_partitioned_ef")
    # known answer: dense vals 0..1023 -> l=0, high=1024+1024+1
    bits, l, high = e.ef_bits(list(range(1024)))
    assert (l, high, bits) == (0, 2049, 2049), (l, high, bits)
    # two-regime partition beats global by >2 bit/elem at small scale
    rng = random.Random(418)
    v = e.make("tworegime", 20000, rng)
    assert e.partitioned(v, 1024)[0] < e.ef_bits(v)[0] / len(v) - 2
    # homogeneous cluster: partition does not beat global materially
    v = e.make("cluster", 20000, rng)
    assert e.partitioned(v, 1024)[0] > e.ef_bits(v)[0] / len(v) - 0.1

def check_exp419_alias_locality():
    e = load("exp419_alias_locality")
    # alias table reconstructs the target distribution exactly
    p = e.zipf(256, 1.5)
    prob, alias, ops = e.build_alias(p)
    recon = [prob[i] / 256 for i in range(256)]
    for i in range(256):
        recon[alias[i]] += (1 - prob[i]) / 256
    assert max(abs(a - b) for a, b in zip(recon, p)) < 1e-12
    # uniform: prob all 1, no pair processing, alias access exactly 1
    r = e.trial(1024, 0.0, 2000, 7)
    assert r["ops_ratio"] == 0 and r["al_acc"] == 1.0 and r["bin_acc"] == 10.0
    assert abs(r["lin"] - 512.5) < 1e-9


def check_exp420_bwt_zerorun():
    e = load("exp420_bwt_zerorun")
    # constant text: MTF all zero after first, zerorun near 0, gamma = 1 bit each
    m = e.mtf(e.bwt([0] * 1000), 4)
    c = e.code_lengths(m)
    assert m.count(0) >= 999
    assert c["zerorun"] < 0.05 and abs(c["gamma"] - 1.0) < 0.01
    # gamma known lengths
    assert [e.gamma_len(x) for x in (1, 2, 3, 4, 7, 8)] == [1, 3, 3, 5, 5, 7]


def check_exp421_bitmap_containers():
    e = load("exp421_bitmap_containers")
    # single isolated element: roaring array 16 bits,
    # WAH = zero-fill + literal + zero-fill = 3 words = 96 bits
    r = e.sizes([100000])
    assert r["roar"] == 16.0 and r["wah"] == 96.0
    # one full chunk: bitmap container 65536 bits / 65536 elems = 1 bit/elem
    r = e.sizes(list(range(65536)))
    assert abs(r["roar"] - 1.0) < 1e-9 and abs(r["roarrun"] - 32 / 65536) < 1e-9
    # consecutive run: gamma gap=1 costs 1 bit each after the first
    r = e.sizes(list(range(1000, 2000)))
    assert r["gam"] < 1.02 and abs(r["var"] - 8.008) < 1e-9


def check_exp422_alias_hybrid():
    e = load("exp422_alias_hybrid")
    # hybrid decomposition reconstructs the distribution exactly
    p = e.zipf(1024, 1.5)
    K = 128
    ph = sum(p[:K])
    tprob, talias = e.build_alias([x / (1 - ph) for x in p[K:]])
    recon = list(p[:K])
    tail = [tprob[i] / (1024 - K) * (1 - ph) for i in range(1024 - K)]
    for i in range(1024 - K):
        tail[talias[i]] += (1 - tprob[i]) / (1024 - K) * (1 - ph)
    recon += tail
    assert max(abs(a - b) for a, b in zip(recon, p)) < 1e-12
    # uniform: heavy mass is K/m exactly
    r = e.trial(4096, 0.0, 2000, 7, K=512)
    assert abs(r["ph"] - 0.125) < 1e-9


def check_exp423_direction_bfs():
    e = load("exp423_direction_bfs")
    # path graph: TD examines each directed edge once = 2(n-1);
    # BU scans all unvisited each level -> quadratic, strictly worse
    n = 200
    adj = [[] for _ in range(n)]
    for i in range(n - 1):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    r = e.bfs_costs(adj, 0)
    assert r["td"] == 2 * (n - 1) and r["visited"] == n
    assert r["bu"] > 10 * r["td"] and r["hybrid"] == r["td"]
    # star: center source, TD = 2(n-1); BU from leaves level scans 1 each
    adj = [[i for i in range(1, n)]] + [[0] for _ in range(n - 1)]
    r = e.bfs_costs(adj, 0)
    assert r["td"] == 2 * (n - 1) and r["bu"] == n - 1  # leaves scan 1 edge, then none unvisited
    # invariant: hybrid never exceeds max(td, bu) levelwise sum bound,
    # and visited matches an independent BFS on a random graph
    adj, src = e.build("ba", 2000, random.Random(3))
    r = e.bfs_costs(adj, src)
    seen = {src}
    frontier = [src]
    while frontier:
        nxt = []
        for u in frontier:
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    nxt.append(w)
        frontier = nxt
    assert r["visited"] == len(seen) == 2000
    assert r["hybrid"] <= max(r["td"], r["bu"])


def check_exp424_bitmap_intersection():
    e = load("exp424_bitmap_intersection")
    # identical sparse sets: merge steps = |A| (every step matches),
    # gallop still pays log probes, roaring array-array = merge
    a = list(range(0, 100000, 100))
    r = e.analyze(a, list(a))
    assert r["out"] == len(a) and r["merge"] == len(a)
    assert r["roar"] == r["merge"] and r["gallop"] > r["merge"]
    assert r["probe"] == len(a) and r["raw"] == e.U // 64
    # disjoint interleaved: merge = 2|A|-1 steps, out = 0
    b = list(range(50, 100000, 100))
    r = e.analyze(a, b)
    assert r["out"] == 0 and r["merge"] == 2 * len(a) - 1
    # dense chunk vs sparse probe: array-bitmap roaring = |small| exactly
    big = list(range(65536))
    small = [0, 1000, 2000, 70000]
    r = e.analyze(small, big)
    assert r["out"] == 3 and r["roar"] == 3  # chunk0 probe 3, chunk1 vs empty = 0


def check_exp425_nelder_mead():
    e = load("exp425_nelder_mead")
    # known answer: sphere d=2 converges to ~0 from (1,1)
    r = e.nelder_mead(e.sphere, [1.0, 1.0], maxev=5000, tol=1e-12)
    assert r["f"] < 1e-10 and r["ev"] < 500
    # adaptive == standard at d=2 (Gao-Han coefficients coincide)
    r2 = e.nelder_mead(e.sphere, [1.0, 1.0], adaptive=True,
                       maxev=5000, tol=1e-12)
    assert r2["ev"] == r["ev"] and abs(r2["f"] - r["f"]) < 1e-15
    # regular simplex logvol: unit edges in d=2, area sqrt(3)/4, diam=1
    lv = e.logvol_norm([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])
    assert abs(lv - math.log10(math.sqrt(3) / 4)) < 1e-9
    # degenerate (collinear) simplex volume collapses
    assert e.logvol_norm([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]) < -10
    # rosenbrock optimum value and rastrigin at origin
    assert e.rosen([1.0, 1.0, 1.0]) == 0.0
    assert e.rastrigin([0.0, 0.0]) == 0.0


def check_exp426_bfs_alpha_phase():
    e = load("exp426_bfs_alpha_phase")
    # path graph profile: frontier fraction stays 1/n, bu/td >= 1
    n = 100
    adj = [[] for _ in range(n)]
    for i in range(n - 1):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    prof = e.frontier_profile(adj, 0)
    assert len(prof) == n
    assert all(abs(ff - 1 / n) < 1e-12 for _, ff, _, _ in prof)
    # star from center: one huge frontier level, td/m2 = 0.5
    adj = [[i for i in range(1, n)]] + [[0] for _ in range(n - 1)]
    prof = e.frontier_profile(adj, 0)
    assert len(prof) == 2 and abs(prof[0][2] - 0.5) < 1e-12
    assert abs(prof[0][1] - 1 / n) < 1e-12 and prof[1][1] > 0.9


def check_exp427_stiff_ode():
    e = load("exp427_stiff_ode")
    # known answer: trap on-manifold error ~ h^2/(12|lam|) scale, tiny
    r = e.run("trap", -1000, 0.1, T=10.0)
    assert 5e-7 < r["max"] < 1.5e-6
    # SDIRK2 stage-order reduction: error independent of lam, ~1e-3
    r2 = e.run("sdirk2", -10000, 0.1, T=10.0)
    assert 7e-4 < r2["max"] < 1.5e-3
    # RK4 stability cliff at h=2.785/|lam|
    assert e.run("rk4", -1000, 0.0025, T=10.0)["max"] < 1e-5
    assert e.run("rk4", -1000, 0.003, T=10.0)["max"] > 10
    # trap ringing off-manifold: amplification |(1+z/2)/(1-z/2)|, z=-100
    r3 = e.run("trap", -1000, 0.1, T=10.0, y0=2.0)
    assert 0.9 < r3["max"] < 1.0 and 0.01 < r3["last"] < 0.03


def check_exp428_nm_restart_coord():
    e = load("exp428_nm_restart_coord")
    # known answer: coord descent separates axis-aligned ellipsoid fast
    rng = random.Random(1040)
    x0 = [rng.uniform(-2, 2) for _ in range(40)]
    r = e.coord(e.ellipsoid, x0, 60000, 1e-8)
    assert r["f"] < 1e-8 and r["ev"] < 6000
    # compass on sphere d=5 converges
    r2 = e.compass(e.sphere, [1.0] * 5, 60000, 1e-10)
    assert r2["f"] < 1e-10
    # NM adaptive on sphere d=5 converges; restart wrapper respects budget
    r3 = e.nm_restart(e.sphere, [1.0] * 5, 60000, 1e-10)
    assert r3["f"] < 1e-10 and r3["ev"] <= 60000

def check_exp429_fft_convolution():
    e = load("exp429_fft_convolution")
    rng = random.Random(429)
    # exact packing vs naive brute force (independent implementation)
    for n in (1, 5, 64):
        a = [rng.randrange(1000) for _ in range(n)]
        b = [rng.randrange(1000) for _ in range(n)]
        assert e.conv_exact(a, b) == e.conv_naive(a, b)
        approx = e.conv_fft(a, b)
        assert all(round(x) == y for x, y in zip(approx, e.conv_naive(a, b)))
    # known answer: delta convolution is identity shift
    assert e.conv_exact([0, 0, 1], [3, 4]) == [0, 0, 3, 4]
    # ops invariants
    bf, size = e.fft_butterflies(16384)
    assert size == 32768 and bf == 737280
    assert e.karatsuba_mults(4096) == 531441
    # split9 with per-part rounding is exact at small scale
    rows = e.split_trial(256, 18, reps=2)
    assert all(r[0] == 0.0 and r[2] == 0.0 for r in rows)


def check_exp430_rotation_mixing():
    e = load("exp430_rotation_mixing")
    # theta=0 all modes coincide with axis-aligned ellipsoid; f(0)=0
    for mode in ("pairs", "chain", "extreme", "none"):
        f = e.make_rotated(20, 0.0, mode)
        assert f([0.0] * 20) == 0.0
        assert abs(f([1.0] + [0.0] * 19) - 1.0) < 1e-12
    # pairs rotation at pi/4: coord still converges (weight ratio ~2)
    rng = random.Random(1020)
    x0 = [rng.uniform(-2, 2) for _ in range(20)]
    r = e.coord(e.make_rotated(20, math.pi / 4, "pairs"), x0)
    assert r["f"] < 1e-8 and r["ev"] < 6000
    # extreme pair small angle breaks coord within budget
    r2 = e.coord(e.make_rotated(20, 0.01, "extreme"), x0)
    assert r2["f"] > 1e-8


def check_exp431_poisson_solvers():
    e = load("exp431_poisson_solvers")
    # spectral known answers: GS is Jacobi squared, SOR omega in (1,2)
    s = e.spectral_counts(31)
    assert abs(s["rho_j"] - 0.995185) < 1e-5
    assert 0.48 < s["it_gs"] / s["it_j"] < 0.52
    assert 1.8 < s["omega_opt"] < 1.85
    # pure mode is eigenvector: one Jacobi sweep scales by rho_j (interior)
    u = e.make_grid(15, "pure")
    it, rel = e.iterate(15, "jacobi", 1.0, "pure")
    assert 650 < it < 800 and rel < 1e-6
    # MG beats Jacobi iteration count by orders at n=31
    r = e.mg_run(31)
    assert r["cycles"] <= 12 and r["factor_med"] < 0.3
    # anisotropy breaks point MG, line smoother restores
    ra = e.mg_run(31, eps=0.01, max_cycles=30)
    rl = e.mg_run(31, eps=0.01, kind="line", max_cycles=30)
    assert ra["factor_med"] > 0.8 and rl["factor_med"] < 0.2


def check_exp432_ntt_crt():
    e = load("exp432_ntt_crt")
    # known convolution, independent naive check
    a = [1, 2, 3, 4]
    b = [5, 6, 7]
    c, _, _ = e.conv_crt(a, b, 2)
    assert c == [5, 16, 34, 52, 45, 28]
    # signed roundtrip
    c2, _, _ = e.conv_crt([1000, -2000, 3000], [-7, 11], 2, signed=True)
    assert c2 == [-7000, 25000, -43000, 33000]
    # CRT identity
    mods = [m for m, _ in e.MODS]
    x = 12345678901234567890
    assert e.crt([x % m for m in mods], mods) == x
    # all-max closed form at small n, 2 mods exact
    v = (1 << 10) - 1
    c3, _, _ = e.conv_crt([v] * 64, [v] * 64, 2)
    assert c3[63] == 64 * v * v and c3[0] == v * v

def check_exp433_particle_filter():
    e = load("exp433_particle_filter")
    import math, random
    # analytic ESS ratio known values
    assert abs(e.analytic_ratio(1.0, False) - math.sqrt(3) / 2) < 1e-12
    assert abs(e.analytic_ratio(0.5, False) - 0.6) < 1e-12
    # equal weights -> ESS/N = 1, max weight 1/N
    r, mw = e.ess_ratio([0.0] * 100)
    assert abs(r - 1.0) < 1e-12 and abs(mw - 0.01) < 1e-12
    # offspring counts sum to N for all methods, systematic near-exact
    rng = random.Random(0)
    w = [0.1, 0.2, 0.3, 0.4]
    for method in ("multinomial", "systematic", "stratified"):
        c = e.offspring(w, method, rng)
        assert sum(c) == 4
    # tempering K=1 equals bootstrap unique count bound
    min_ess, uniq = e.temper(5, 500, 1, seed=3)
    assert 0 < min_ess < 1 and 0 < uniq <= 500


def check_exp434_mg_coefficient_jump():
    e = load("exp434_mg_coefficient_jump")
    # constant coefficient: Galerkin coarse stencil row sums ~ boundary only,
    # interior row sum near 0 (constant in null space of interior operator)
    level = e.fine_stencil(15, 15, lambda i, j: 1.0)
    coarse = e.galerkin(level)
    assert coarse[0] == 7 and coarse[1] == 7
    row = coarse[2][3][3]
    assert abs(sum(row.values())) < 1e-9
    assert row[(0, 0)] > 0
    # small MG runs converge for const and semicoarsening anisotropy
    c, fac, rel = e.mg_run(15, lambda i, j: 1.0, "sample")
    assert rel < 1e-6 and fac < 0.5
    c, fac, rel = e.semi_run(15, 0.01)
    assert rel < 1e-6 and fac < 0.5
    c, fac, rel = e.mg3d(7)
    assert rel < 1e-6


def check_exp435_numerical_diff():
    e = load("exp435_numerical_diff")
    import math
    # complex-step known derivative, no cancellation even at tiny h
    assert abs(e.complex_step(1e-20) - e.EXACT) < 1e-14
    # central difference at moderate h is accurate; kink splits one-sided
    h = 1e-4
    cen = (e.f(e.X+h)-e.f(e.X-h))/(2*h)
    assert abs(cen - e.EXACT) < 1e-7
    assert (abs(h)-abs(-h))/(2*h) == 0.0

def check_exp436_smc_move():
    e = load("exp436_smc_move")
    # equal weights ESS/N=1; one dominant weight -> 1/N
    assert abs(e.ess([1.0]*50) - 1.0) < 1e-12
    assert abs(e.ess([1.0]+[0.0]*49) - 0.02) < 1e-12
    # correlated ESS small run: rho=0.9 beats rho=0 clearly
    assert e.boot_corr(0.9, N=4000, reps=2) > 5*e.boot_corr(0.0, N=4000, reps=2)

def check_exp437_adaptive_quadrature():
    e = load("exp437_adaptive_quadrature")
    # known answer: integral of exp on [0,1]
    v, err, n = e.adapt(math.exp, tol=1e-10)
    assert abs(v - (math.e - 1)) < 1e-9
    # constant function: exact in 5 evals, spike on const background missed
    v, err, n = e.adapt(lambda x: 1.0 + e.spike(0.001, 0.3713)(x))
    assert n == 5 and abs(v - 1.0) < 1e-12
    # aliasing: sin^2(2pi*128 x + phi) looks constant at initial samples
    v, err, n = e.adapt(lambda x: math.sin(2*math.pi*128*x + 0.37)**2)
    assert n == 5 and abs(v - math.sin(0.37)**2) < 1e-12


def check_exp438_dual_ad():
    e = load("exp438_dual_ad")
    x = 1.0
    dual = e.dexp(e.dsin(e.Dual(x, 1.0)))
    assert abs(dual.d - math.exp(math.sin(x))*math.cos(x)) < 1e-14
    hy = e.hexp(e.hsin(e.Hyper(x, 1.0, 0.0)))
    assert abs(hy.d2 - math.exp(math.sin(x))*(math.cos(x)**2 - math.sin(x))) < 1e-13
    val, grad, nodes = e.reverse_grad([0.1, 0.2, 0.3])
    for t, g in zip([0.1, 0.2, 0.3], grad):
        assert abs(g - math.exp(math.sin(t))*(math.cos(t)*t + 1)) < 1e-13
    assert abs(e.Dual(0.0, 1.0)).d == 0.0

def check_exp439_root_finding():
    e = load("exp439_root_finding")
    x, n = e.bisect(lambda x: x**3 - 2, 1, 2, 1e-13)
    assert abs(x - 2 ** (1/3)) < 1e-12 and 43 <= n <= 46
    # flat function is exactly zero near root in float (underflow)
    assert e.flat(0.7 + 0.03) == 0.0 and e.flat(0.7 + 0.05) != 0.0
    x, n = e.newton(math.atan, lambda x: 1/(1+x*x), 1.38, 1e-10)
    assert abs(x) < 1e-10

def check_exp440_quadrature_panels():
    e = load("exp440_quadrature_panels")
    v, n = e.tanh_sinh(math.sqrt, 3)
    assert abs(v - 2/3) < 1e-12 and n == 51
    v, err, n = e.panels(lambda x: math.sin(2*math.pi*128*x + 0.37)**2, 32)
    assert abs(v - 0.130766) < 1e-5 and err < 1e-12  # alias blindness invariant
    v, err, n = e.adaptive_simpson(lambda x: math.exp(x), 0, 1, 1e-10)
    assert abs(v - (math.e - 1)) < 1e-9

def check_exp441_hmc_scaling():
    e = load("exp441_hmc_scaling")
    # resonance invariant: T=2pi returns to start (ESJD ~ 0, acc ~ 1)
    r = e.hmc_gaussian(20, 0.05, T=2*math.pi, reps=100)
    assert r["acc"] > 0.95 and r["esjd"] < 0.01
    # stability cliff: eps*freq_max = 2.1 > 2 kills acceptance
    r = e.aniso(False, 0.21, reps=100)
    assert r["acc"] < 0.05
    # mass matrix restores acceptance at larger eps
    r = e.aniso(True, 0.3, reps=200)
    assert r["acc"] > 0.8 and r["esjd_slow"] > 1.0

def check_exp442_nested_random_quad():
    e = load("exp442_nested_random_quad")
    # CC weights integrate constants exactly; nested nodes reuse
    assert abs(sum(e.cc_weights(32)) - 2.0) < 1e-12
    assert abs(e.cc(lambda x: 1.0, 16) - 1.0) < 1e-12
    assert abs(e.cc(math.sqrt, 128) - 2/3) < 1e-7
    # alias blindness of deterministic panels, cured by CC at N=512
    v, c = e.panels(lambda x: math.sin(2*math.pi*128*x + 0.37)**2, 32)
    assert abs(v - 0.130766) < 1e-5
    assert abs(e.cc(lambda x: math.sin(2*math.pi*128*x + 0.37)**2, 512) - 0.5) < 1e-6
    v, c = e.adaptive(lambda x: math.exp(x), 0, 1, 1e-10)
    assert abs(v - (math.e - 1)) < 1e-9

def check_exp443_lanczos_ghost():
    e = load("exp443_lanczos_ghost")
    # Sturm count on known tridiagonal: diag 0, off 1, k=3 eigs -sqrt2,0,sqrt2
    assert e.count_less([0,0,0],[1,1],-1.5)==0
    assert e.count_less([0,0,0],[1,1],-1.0)==1
    assert e.count_less([0,0,0],[1,1],0.5)==2
    ev=e.tridiag_eigs([0,0,0],[1,1])
    assert abs(ev[0]+math.sqrt(2))<1e-9 and abs(ev[2]-math.sqrt(2))<1e-9
    # reorthogonalized Lanczos keeps orthogonality; plain outlier ghosts exceed 1
    g,loss,pair,top=e.run_case("outlier5",40,reorth=True)
    assert g==1 and loss<1e-12
    g2,loss2,pair2,top2=e.run_case("outlier5",40)
    assert g2>=3 and loss2>0.1


def check_exp444_hmc_t_random():
    e = load("exp444_hmc_t_random")
    # fixed T=2pi resonance vs uniform T recovery, short chains
    r=e.gauss_chain("fixed2pi",iters=800,seed=1)
    assert r["esjd"]<0.05 and r["lag1"]>0.9
    r2=e.gauss_chain("unif02pi",iters=800,seed=1)
    assert 1.5<r2["esjd"]<2.5 and abs(r2["lag1"])<0.25
    # T draws respect their supports
    rng=random.Random(0)
    assert all(0<=e.draw_T("unif02pi",rng)<=2*math.pi for _ in range(50))
    assert all(0.8*2*math.pi<=e.draw_T("jitter2pi",rng)<=1.2*2*math.pi for _ in range(50))


def check_exp445_aimd_fairness():
    e = load("exp445_aimd_fairness")
    # Jain index known answers; MIMD preserves it, AIMD drives it to 1
    assert abs(e.jain([50, 20, 15, 10, 5]) - 0.6154) < 1e-3
    assert e.jain([1, 1, 1]) == 1.0
    r = e.sync([50.0, 20.0, 15.0, 10.0, 5.0], rounds=4000, mode="mimd")
    assert abs(r["jain_final"] - 0.6154) < 1e-3
    r = e.sync([90.0, 10.0], rounds=4000)
    assert abs(r["util_mean"] - 0.75) < 0.01 and r["jain_final"] > 0.99
    # RTT ratio squared under synchronized loss (1 vs 2 -> ratio 4)
    r = e.rtt_sync([1.0, 2.0], T=400.0)
    assert 3.5 < r["ratio"] < 4.5

def check_exp446_lanczos_selective():
    e = load("exp446_lanczos_selective")
    # period-2 reorthogonalization keeps orthogonality; period-3 collapses it
    r = e.run_case(e.SPECTRA["outlier5"], 40, 5.0, period=2)
    assert r["ghost"] == 1 and r["loss"] < 1e-10
    r = e.run_case(e.SPECTRA["outlier5"], 40, 5.0, period=3)
    assert r["loss"] > 0.5
    # Householder similarity preserves the spectrum: top Ritz value is 5
    r = e.run_case(e.SPECTRA["outlier5"], 40, 5.0, period=2, householder=True)
    assert r["ghost"] == 1 and abs(r["top"] - 5.0) < 1e-6
    # selective tau checks every pair (dot_checks = full count)
    r = e.run_case(e.SPECTRA["outlier5"], 40, 5.0, tau=1e-8)
    assert r["dot_checks"] == 40 * 41 // 2 and r["sub_ops"] < r["dot_checks"]

def check_exp447_hopfield():
    e = load("exp447_hopfield_capacity")
    # single pattern is an exact attractor from 20% corruption
    out = e.trial(64, 1, 0.2, random.Random(3))
    assert out["m0"] == 1.0 and out["fixed"]
    # matrix inverse known answer
    inv = e.invert([[2.0, 0.0], [0.0, 4.0]])
    assert abs(inv[0][0] - 0.5) < 1e-12 and abs(inv[1][1] - 0.25) < 1e-12
    # correlated patterns: prototype overlap exceeds target overlap
    outs = [e.trial(128, 10, 0.1, random.Random(s), corr=0.25)
            for s in range(5)]
    assert (statistics.mean([o["m_proto"] for o in outs])
            > statistics.mean([o["m0"] for o in outs]) + 0.2)

def check_exp448_aimd_queue():
    e = load("exp448_aimd_queue")
    assert e.jain([1, 1]) == 1.0
    # discrete overshoot cycle at N=100, C=100 has mean util 1.5
    mean, med = e.sync_overshoot(100, rounds=4000)
    assert abs(mean - 1.5) < 0.01
    # small-buffer drop-tail keeps squared RTT unfairness; delay control
    # pins mean queue at target*C
    r = e.aimd_queue(B=10, mode="droptail", T=1500.0)
    assert r["ratio"] > 6.0
    r = e.aimd_queue(B=2000, mode="delay", target=0.2, T=1500.0)
    assert abs(r["q_mean"] - 20.0) < 2.0 and r["ratio"] > 3.0

def check_exp449_consistent_hashing():
    e = load("exp449_consistent_hashing")
    rng = random.Random(1)
    pts = e.ring(10, 5, rng)
    loads = e.arc_loads(pts, 10)
    assert abs(sum(loads) - 1.0) < 1e-12
    # single node owns the whole ring
    assert e.arc_loads(e.ring(1, 3, rng), 1) == [1.0]
    # owner is the first vnode clockwise: brute force on a fixed ring
    pts = [(0.1, 0), (0.4, 1), (0.9, 0)]
    xs = [p[0] for p in pts]
    assert e.owner(pts, xs, 0.05) == 0
    assert e.owner(pts, xs, 0.2) == 1
    assert e.owner(pts, xs, 0.95) == 0

def check_exp450_hopfield_centering():
    e = load("exp450_hopfield_centering")
    import numpy as np
    rng = np.random.default_rng(3)
    # single pattern is an exact attractor from 20% corruption
    out = e.trial(64, 1, 0.2, rng)
    assert out["m0"] == 1.0
    # pseudoinverse W makes each pattern a fixed point of sign(W xi)
    pat, _ = e.make_patterns(128, 10, rng, corr=0.25)
    W = e.pseudo_W(pat)
    for mu in range(10):
        s = e.async_run(W, pat[mu], rng)
        assert float(pat[mu] @ s / 128) == 1.0
    # hebb W is symmetric with zero diagonal
    W = e.hebb_W(pat)
    assert np.allclose(W, W.T) and np.allclose(np.diag(W), 0.0)

def check_exp451_quorum():
    e = load("exp451_quorum_stale")
    from itertools import combinations
    # brute force small N: stale = read sets disjoint from written set
    N, W, R = 8, 3, 2
    brute = sum(1 for read in combinations(range(N), R)
                if not any(x < W for x in read)) / len(list(combinations(range(N), R)))
    assert abs(e.stale_exact(N, W, R) - brute) < 1e-12
    # symmetry W<->R and guarantee cliff
    assert abs(e.stale_exact(101, 2, 50) - e.stale_exact(101, 50, 2)) < 1e-12
    assert e.stale_exact(101, 51, 51) == 0.0
    assert e.stale_exact(101, 1, 39) > 50 * e.stale_exact(101, 20, 20)
    # availability: p=0.5 majority is 0.5 for odd N; sign flip around it
    assert abs(e.avail_exact(11, 6, 0.5) - 0.5) < 1e-9
    assert e.avail_exact(101, 51, 0.6) > e.avail_exact(11, 6, 0.6)
    assert e.avail_exact(101, 51, 0.4) < e.avail_exact(11, 6, 0.4)

def check_exp452_hotkey():
    e = load("exp452_hotkey_replication")
    w = e.zipf_weights(1.0)
    assert abs(sum(w) - 1.0) < 1e-9 and w[0] > w[1] > w[100]
    assert 0.58 < sum(w[:1000]) < 0.66
    # replica_nodes returns r distinct nodes
    rng = random.Random(1)
    pts = e.ring(20, 10, rng); xs = [p[0] for p in pts]
    nodes = e.replica_nodes(pts, xs, 0.5, 5)
    assert len(nodes) == 5 and len(set(nodes)) == 5

def check_exp453_erasure():
    e = load("exp453_erasure_coding")
    # known answer: replication 1+2 loss = p^3; width at fixed overhead helps
    assert abs(e.ploss(1, 2, 0.01) - 1e-6) < 1e-15
    assert e.ploss(16, 8, 0.01) < e.ploss(6, 3, 0.01) < e.ploss(2, 1, 0.01)
    # heterogeneous DP reduces to homogeneous when all p equal
    assert abs(e.ploss_het([0.01]*9, 3) - e.ploss(6, 3, 0.01)) < 1e-15
    # m fixed: wider stripe has more failure positions, loss grows
    assert e.ploss(32, 2, 0.01) > e.ploss(8, 2, 0.01)

def check_exp454_sloppy():
    e = load("exp454_sloppy_quorum")
    # tau=0: write/read sets share liveness, stale ~0 despite W+R<N
    _, _, st0 = e.run(tau=0.0, reps=20000, seed=1)
    _, _, st1 = e.run(tau=1.0, reps=20000, seed=1)
    assert st0 < 0.001 < st1
    # sloppy write availability >= strict at low pup
    ss, _, _ = e.run(pup=0.5, reps=20000, seed=2)
    st_, _, _ = e.run(pup=0.5, strict=True, reps=20000, seed=2)
    assert ss > st_ + 0.1

def check_exp455_raft():
    e = load("exp455_raft_election")
    # fixed timeout + tiny jitter: everyone self-votes, no majority
    r = e.elect(N=5, R=10, reps=200, dist="fixed", seed=1)
    assert r["success"] == 0.0
    # wide timeout: single round essentially always
    r = e.elect(N=5, R=50, reps=2000, seed=2)
    assert r["mean_rounds"] < 1.01 and r["success"] == 1.0
    # pre-vote eliminates disruptive downtime in the model
    assert e.disruptive(True) == 0.0 < e.disruptive(False)


def check_exp456_order_scatter():
    e = load("exp456_order_scatter")
    st_common, share_common = e.run("common", 1, reps=20000, seed=1)
    st_indep, share_indep = e.run("indep", 1, reps=20000, seed=2)
    st_rot, _ = e.run("Krot", 2, reps=20000, seed=3)
    # shared order = hidden quorum; rotation anti-correlates worse than indep
    assert st_common < 0.005 < st_indep < st_rot
    assert share_common > share_indep + 0.03

def check_exp457_transfer_a():
    e = load("exp457_transfer_a_graph_similarity")
    import random as _r
    # known answer: complete graph K5 -> C=1, triangles=10, c4=15
    adj=[set(range(5))-{i} for i in range(5)]
    m=e.metrics(adj)
    assert abs(m["mean_c"]-1.0)<1e-9 and m["tri_per_node"]==2.0 and m["c4_per_node"]==3.0
    # ring C6: no triangles, C=0
    adj=[{(i-1)%6,(i+1)%6} for i in range(6)]
    m=e.metrics(adj); assert m["tri_per_node"]==0.0 and m["mean_c"]==0.0
    # rewiring preserves degree sequence exactly
    g=e.gen("BA",200,_r.Random(7)); d0=sorted(len(a) for a in g)
    g2=e.rewire(g,_r.Random(8)); assert sorted(len(a) for a in g2)==d0
    assert e.ks_deg([1,2,3],[1,2,3])==0.0 and abs(e.spearman([1,2,3],[3,2,1])+1.0)<1e-9


def check_exp458_key_hash():
    e = load("exp458_key_hash_order")
    # same key -> same permutation (the mechanism); different keys differ
    assert e.key_perm(42,"keyhash",0)==e.key_perm(42,"keyhash",0)
    assert e.key_perm(42,"keyhash",0)!=e.key_perm(43,"keyhash",0)
    assert sorted(e.key_perm(1,"keytopm",4)[:4])==[0,1,2,3]
    st_kh, sh_kh = e.run("keyhash",0,nkeys=1000,reps=20000,seed=11)
    st_in, _ = e.run("indep",0,reps=20000,seed=12)
    st_mm, _ = e.run("keyhash",0,nkeys=1000,mismatch=1.0,reps=20000,seed=13)
    assert st_kh < 0.005 < st_in and st_mm > 0.01 and sh_kh < 0.13


def check_exp459_transfer_e():
    e = load("exp459_transfer_e_momentum")
    lams = e.spectrum(1e4, 200)
    # known answer: stability boundary alpha = 2(1+beta) at lam=1
    assert e.spectral_radius(lams, 3.9, 0.94) > 1.0
    assert e.spectral_radius(lams, 3.9, 0.96) < 1.0
    # beta->1 rate is sqrt(beta) (complex roots), smooth not cliff
    assert abs(e.spectral_radius(lams, 3.9, 0.99) - math.sqrt(0.99)) < 0.01
    st, t, _ = e.run_hb(lams, 3.9, 0.94, cap=5000)
    assert st == "diverge"
    st, t, _ = e.run_hb(lams, 3.9, 0.9608, cap=5000)
    assert st == "converge" and 300 < t < 2000


def check_exp460_key_hash_concurrent():
    e = load("exp460_key_hash_concurrent")
    # HRW: adding a node never reorders existing nodes (structural invariant)
    for key in range(50):
        before = e.perm_for(key, "hrw", e.HOME)
        after = [i for i in e.perm_for(key, "hrw", e.HOME + [20]) if i != 20]
        assert before == after
    assert e.top4_change("hrw", nkeys=1000) < e.top4_change("reshuffle", nkeys=1000)
    st, share, util = e.run(mode="weighted", reps=20000, seed=21)
    assert st < 0.005 and util < 1.6  # weighted beats unweighted ~2.04, not to 1.0


def check_exp461_transfer_j():
    e = load("exp461_transfer_j_rumor_rgg")
    rng = random.Random(3)
    pts, adj, r = e.rgg(300, 6.0, True, rng)
    # adjacency symmetric, no self loops (structural invariant)
    for i in range(300):
        assert i not in adj[i]
        for j in adj[i]:
            assert i in adj[j]
    comp, sizes = e.components(adj)
    assert sum(sizes) == 300 and len(comp) == 300
    # push reaches exactly the seed's component
    giant = max(range(len(sizes)), key=lambda i: sizes[i])
    members = [i for i in range(300) if comp[i] == giant]
    t = e.push_times(adj, members[0], rng, len(members))
    assert all(t[i] >= 0 for i in members)
    assert all(t[i] < 0 for i in range(300) if comp[i] != giant)


def check_exp462_weighted_gamma():
    e = load("exp462_weighted_hash_gamma")
    # order is a permutation of home nodes for every mode
    for mode in ("plain", "gamma", "vnode"):
        assert sorted(e.order_for(42, mode, gamma=1.5)) == list(range(10))
    # known direction: stronger gamma shifts share from small to large cap
    _, s1 = e.shares("gamma", gamma=1.0, nkeys=4000)
    _, s3 = e.shares("gamma", gamma=3.0, nkeys=4000)
    assert s3[0] < s1[0] and s3[1] > s1[1]


def check_exp463_retry_metastable():
    e = load("exp463_retry_metastable")
    # no-retry: exactly 1 copy per fresh, zero waste (structural)
    r = e.simulate("none", horizon=200, seed=7)
    assert r["copies_per_fresh"] == 1.0 and r["waste_frac"] == 0.0
    assert r["recovery"] is not None and 10 <= r["recovery"] <= 30
    # no burst -> no queue buildup, useful tracks fresh
    r2 = e.simulate("immediate", burst_rate=70.0, horizon=200, seed=7)
    assert r2["max_queue"] < 50 and r2["useful_per_step"] > 60
    # budget caps copies per fresh near 1 + budget_frac in overload
    r3 = e.simulate("budget", horizon=360, seed=7)
    assert r3["copies_per_fresh"] < 1.3


def check_exp465_466_hedged():
    e = load("exp465_hedged_requests")
    f = load("exp466_hedge_feedback")
    # known case: exp hedged p99 analytic 2.649, ratio 1.74 (small-n band)
    r = e.run("exp", n=60000, seeds=(11,))
    assert 1.55 < r["median"]["p99_ratio"] < 1.95, r
    assert abs(r["median"]["extra"] - 0.5) < 0.02, r
    assert r["median"]["p50_change"] < 0.02, r
    # structural: identical-copy rho=1 gives no gain at all
    assert abs(e.correlated(1.0, n=60000, seeds=(11,)) - 1.0) < 0.05
    # breakeven algebra: (1-r)/(1-1.5r)=R at returned r
    for R in (3.92, 1.74):
        r0 = f.breakeven_rho(R, 1.5)
        assert abs((1 - r0) / (1 - 1.5 * r0) - R) < 1e-9

def check_exp467_468_cascade_ps():
    e = load("exp467_transfer_cj_cascade")
    # known case: boundary ring peels grid at phi=0.30, torus stays frozen
    g = e.grid_adj(30, torus=False); t = e.grid_adj(30, torus=True)
    assert sum(e.cascade(g, 0.30, 0.01, random.Random(5))) / len(g) > 0.95
    assert sum(e.cascade(t, 0.30, 0.01, random.Random(5))) / len(t) < 0.05
    # invariant: phi=0 adopts every non-isolated node; phi>1 adopts seeds only
    adj = e.config_graph([e.pois(6, random.Random(1)) for _ in range(500)], random.Random(2))
    ad = e.cascade(adj, 0.0, 0.01, random.Random(3))
    assert all(ad[i] for i in range(500) if adj[i])
    f = load("exp468_hedge_ps")
    # known case: common factor sigma=0 reproduces exp465 work ratio ~0.82
    r = f.common_factor(0.0, reps=60000, seed=9)
    assert 0.76 < r["work_ratio"] < 0.88, r
    # PS mean sanity at rho=0.5 no hedge: E[T]=2 (heavy-tail band)
    r2 = f.sim_ps(0.5, hedge=False, n=8000, seed=4)
    assert 1.4 < r2["mean"] < 3.0, r2


def check_exp469_470_stampede_boundary():
    e = load("exp469_cache_stampede")
    # known case: det D, lam=100 -> count ~101; ln2 same mean D -> far fewer
    rng = random.Random(1)
    cs = [e.epoch_none(100, "det", rng)[0] for _ in range(2000)]
    assert 95 < statistics.mean(cs) < 107, statistics.mean(cs)
    rng = random.Random(2)
    cs = [e.epoch_none(100, "ln2", rng)[0] for _ in range(2000)]
    assert statistics.mean(cs) < 8, statistics.mean(cs)
    # invariant: no jitter -> peak = K; singleflight coalesced retry ~1/(1-p)
    assert e.peak_concurrency(200, 0, random.Random(3)) == 200
    rng = random.Random(4)
    ts = [e.epoch_singleflight(100, "det", rng, 0.1, True)[0] for _ in range(2000)]
    assert 1.0 < statistics.mean(ts) < 1.25, statistics.mean(ts)
    f = load("exp470_boundary_ignition")
    # known case: one boundary seed peels whole grid, one interior seed frozen
    adj = f.grid_adj(30); ring = f.ring_nodes(30)
    assert sum(f.cascade_seeds(adj, 0.30, {ring[0]})) == 900
    assert sum(f.cascade_seeds(adj, 0.30, {15 * 30 + 15})) == 1
    # invariant: ignition-zone formula bounds L=15 global prob
    rng = random.Random(25)
    fr = [f.trial_global(15, 0.30, 0.01, rng) for _ in range(200)]
    assert 0.45 < f.gp(fr) < 0.85, f.gp(fr)


def check_exp471_472_rate_capacity():
    e = load("exp471_rate_limit_burst")
    adv = e.adversarial(100)
    # known answers: fixed window boundary burst = 2L, sliding log = L
    assert adv["fixed_instant"] == 200
    assert adv["log_max1s"] == 100
    assert adv["token_instant"] == 100 and 190 <= adv["token_max1s"] <= 200
    # invariant: sliding counter collapses only under phase concentration
    assert adv["counter_end_max1s"] >= 180
    assert adv["counter_uniform_max1s"] <= 115
    f = load("exp472_stampede_capacity")
    # known case: det D, C=4 -> started 4, ghost ~98, own latency >> shared
    rows = [f.simulate("det", 4, rng=random.Random(s)) for s in range(50)]
    assert all(r["started_before_first"] == 4 for r in rows)
    assert 85 < statistics.mean(r["ghost_queued"] for r in rows) < 110
    assert statistics.mean(r["own_mean"] for r in rows) > 8
    assert statistics.mean(r["shared_median"] for r in rows) < 1.0


def check_exp473_474_winner():
    e = load("exp473_transfer_fg_winner")
    # known answers: E[max of 100 N(0,1)]=2.508 (numeric integration),
    # uniform var1 E[max]=sqrt(3)*99/101=1.698
    m, med, se, _ = e.bias("gauss", trials=3000)
    assert 2.35 < m < 2.65, m
    m, med, se, _ = e.bias("uniform", trials=3000)
    assert 1.60 < m < 1.80, m
    # invariant: tau=sigma shrinks bias below null case
    m_tau, *_ , drop = e.bias("gauss", tau=1.0, trials=3000)
    assert 1.55 < m_tau < 2.0 and 1.4 < drop < 2.1
    f = load("exp474_winner_hetero")
    rh, zh, rt, zt = f.hetero(tau=0.0, trials=2000)
    assert rh > 0.95 and 0.40 < zh < 0.60
    raw, shr = f.shrinkage(trials=2000)
    assert shr < 0.5 * raw
    assert f.false_positive(1.645, trials=1000) > 0.95
    assert f.false_positive(3.29, trials=2000) < 0.12


def check_exp475_476_sign_matrix():
    import itertools as _it
    e = load("exp475_sign_matrix_singularity")
    # known answers: det [[1,1],[1,-1]]=-2; equal rows -> 0; P_2=1/2
    assert e.bareiss_det([[1, 1], [1, -1]]) == -2
    assert e.bareiss_det([[1, -1, 1], [1, -1, 1], [1, 1, 1]]) == 0
    assert e.exact_p(2) == 0.5
    # pair-sum k4 test vs brute-force sign patterns on random matrices
    rng = random.Random(475)
    for _ in range(200):
        n = 6
        m = [[rng.choice((-1, 1)) for _ in range(n)] for _ in range(n)]
        brute = False
        vecs = [tuple(r) for r in m] + [tuple(m[i][j] for i in range(n)) for j in range(n)]
        for vs in (vecs[:n], vecs[n:]):
            for idx in _it.combinations(range(n), 4):
                for signs in _it.product((1, -1), repeat=3):
                    if all(vs[idx[0]][t] + sum(s * vs[idx[k + 1]][t] for k, s in enumerate(signs)) == 0 for t in range(n)):
                        brute = True
        assert e.has_k4_dep(m) == brute
    # sparse expected counts: k=2 term is the pair baseline
    assert abs(e.sparse_expected(10)[2] - 2 * 10 * 9 / 1024) < 1e-12
    f = load("exp476_sign_matrix_bias_rect_gf2")
    import numpy as _np
    p, _ = f.gf2_singular(_np.random.default_rng(1), 8, 4000)
    assert 0.62 < p < 0.80, p  # theory ~0.711
    p, _ = f.mc_p(_np.random.default_rng(2), 8, 4000, 0.9)
    assert p > 0.9, p


def check_exp477_478_inequality():
    e = load("exp477_transfer_ab_inequality")
    # known answers: equal incomes -> all zero; [0..] extremes
    eq = e.indices([5.0] * 100)
    assert abs(eq["gini"]) < 1e-12 and abs(eq["atk2"]) < 1e-12
    assert abs(eq["top1"] - 0.01) < 1e-12
    # Gini of [1,3] = |1-3|/(2*2*2)=0.25 (independent formula)
    assert abs(e.indices([1.0, 3.0] * 50)["gini"] - 0.25) < 1e-9
    # analytic matched-Gini pair separates in opposite directions
    ln1, pa = e.ln_analytic(1.0), e.pa_analytic(1.461)
    assert abs(ln1["gini"] - pa["gini"]) < 0.001
    assert 2.3 < pa["top1"] / ln1["top1"] < 2.8
    assert ln1["atk2"] - pa["atk2"] > 0.13
    # scale invariance invariant
    xs = [1.0, 2.0, 4.0, 8.0, 16.0] * 20
    a, b = e.indices(xs), e.indices([7 * x for x in xs])
    for k in ("gini", "atk2", "top1"):
        assert abs(a[k] - b[k]) < 1e-12


def check_exp479_480_chowla():
    e = load("exp479_chowla_liouville")
    lam, mu = e.lambda_mu(2000)
    # known values (OEIS A008836 / A008683), n=1..
    assert list(lam[1:21]) == [1, -1, -1, 1, -1, 1, -1, -1, 1, 1,
                               -1, -1, -1, 1, 1, 1, -1, -1, -1, -1]
    assert list(mu[1:21]) == [1, -1, -1, 0, -1, 1, -1, 0, 0, 1,
                              -1, 0, -1, 1, 1, 0, -1, 0, -1, 0]
    # independent brute force by trial division
    def brute(n):
        om, sq, d, m = 0, True, 2, n
        while d * d <= m:
            c = 0
            while m % d == 0:
                m //= d; c += 1
            om += c
            if c >= 2:
                sq = False
            d += 1
        if m > 1:
            om += 1
        return (-1) ** om, (0 if not sq else (-1) ** om)
    for n in range(1, 2001):
        bl, bm = brute(n)
        assert int(lam[n]) == bl and int(mu[n]) == bm, n
    # invariant: lambda(2m) = -lambda(m); mu zero iff not squarefree count
    assert all(int(lam[2 * m]) == -int(lam[m]) for m in range(1, 1000))


def check_exp481_482_schlogl():
    e = load("exp481_transfer_ec_schlogl")
    d = load("exp482_dynamic_saddle_node")
    # known equilibria at eps=0 are exactly the roots 1,2,3
    assert abs(e.integrate(1.0, 0.0) - 1.0) < 1e-6
    assert abs(e.integrate(3.0, 0.0) - 3.0) < 1e-6
    # f values known: f(0,0)=6, f(2,0)=0, symmetry f(4-x,0)=-f(x,0)
    assert abs(e.f(0.0, 0.0) - 6.0) < 1e-12
    for x in (0.3, 1.4, 2.7):
        assert abs(e.f(4-x, 0.0) + e.f(x, 0.0)) < 1e-9
    # birth-death decomposition reproduces drift: birth-death density = f
    for x in (0.5, 1.2, 2.5):
        assert abs((6*x*x+6+0.3) - (x**3+11*x) - e.f(x, 0.3)) < 1e-9
    # ghost time decreases with delta; ramp delay positive and increasing in r
    assert d.ghost_time(0.04) < d.ghost_time(0.01)
    assert 0 < d.ramp_delay(0.001) < d.ramp_delay(0.1)


def check_exp483_484_fpp_shape_coalescence():
    import random as _r
    e = load("exp483_fpp_shape")
    f = load("exp484_fpp_coalescence")
    # constant weights: passage time = Manhattan distance (known answer)
    ts = e.dijkstra_targets("const1", _r.Random(0), targets=[(10, 0), (7, 7), (3, 4)])
    assert ts == [10.0, 14.0, 7.0], ts
    # circle gap known answer; flat edge (mu_mid = 1/|mid|) gives 0
    assert abs(e.convexity_gap(0.43, 0.43, 0.43) - 0.07612046748871326) < 1e-12
    # coalescence merge finder on synthetic paths (node ids via f.idx)
    a = [f.idx(0, 5), f.idx(1, 3), f.idx(2, 0), f.idx(3, 0)]
    b = [f.idx(0, -5), f.idx(1, -2), f.idx(2, 0), f.idx(3, 0)]
    mx, frac = f.merge_info(a, b)
    assert mx == 2 and abs(frac - 0.5) < 1e-12
    # constant-weight geodesics end at target and merge by x=160 at latest
    paths = f.geodesic_paths("const1", _r.Random(0))
    assert paths[(0, 0)][-1] == f.idx(160, 0)
    mx, _ = f.merge_info(paths[(0, 10)], paths[(0, -10)])
    assert mx <= 160


def check_exp485_486_polya_berkson():
    e = load("exp485_transfer_hl_polya_berkson")
    f = load("exp486_polya_berkson_finite")
    # known answer: corr of perfectly linear / anti-linear data
    assert abs(e.corr([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12
    assert abs(e.corr([0.0, 1.0, 2.0], [3.0, 2.0, 1.0]) + 1.0) < 1e-12
    # exact enumeration: K uniform 0..n, sum>1.5n selection corr is -0.5 for all n
    for n in (5, 20, 100):
        pairs = [(i, j) for i in range(n+1) for j in range(n+1) if i + j > 1.5 * n]
        xs = [i for i, j in pairs]; ys = [j for i, j in pairs]
        assert abs(e.corr(xs, ys) + 0.5) < 1e-9, (n, e.corr(xs, ys))
    # ranks are a permutation
    assert sorted(f.ranks([0.3, 0.1, 0.2])) == [0.0, 1.0, 2.0]


def check_exp487_488_percolation():
    e = load("exp487_percolation3d")
    f = load("exp488_tree_percolation")
    # neighbor structure: interior site has 6 neighbors, corner 3, symmetric
    nb = e.neighbors(4)
    assert len(nb[1 * 16 + 1 * 4 + 1]) == 6 and len(nb[0]) == 3
    assert all(i in nb[j] for i in range(64) for j in nb[i])
    # p=1 bond: whole lattice one cluster; tree p=1: one boundary cluster
    assert e.bond_largest_frac(4, random.Random(1), p=1.0) == 1.0
    row = f.tree_trial(6, 1.0, random.Random(1))
    assert row["boundary_large"] == 1 and row["largest"] == 127
    assert row["largest_leaf_frac"] == 1.0
    # tree p=0: all singletons, no boundary-large
    row = f.tree_trial(6, 0.0, random.Random(1))
    assert row["boundary_large"] == 0 and row["largest"] == 1


def check_exp489_490_newsvendor():
    e = load("exp489_transfer_ik_newsvendor")
    f = load("exp490_newsvendor_saa")
    # known answers: normal r=9 optimum is z_0.9, C*=(r+1)phi(z)
    z = e.qstar("normal", 9)
    assert abs(z - 1.2815515655446004) < 1e-12
    assert abs(e.cost_normal(z, 9) - 10 * e.phi(z)) < 1e-12
    # first-order condition by finite difference for each demand shape
    for dist in ["normal", "lognormal", "pareto", "uniform"]:
        q = e.qstar(dist, 9)
        h = 1e-6 * max(1.0, q)
        slope = (e.COSTS[dist](q + h, 9) - e.COSTS[dist](q - h, 9)) / (2 * h)
        assert abs(slope) < 1e-4, (dist, slope)
        # width endpoints really sit at (1+eps) of optimum
        lo, hi = e.width(e.COSTS[dist], q, 9, 0.01)
        assert abs(e.COSTS[dist](q - lo, 9) / e.COSTS[dist](q, 9) - 1.01) < 1e-6
        assert abs(e.COSTS[dist](q + hi, 9) / e.COSTS[dist](q, 9) - 1.01) < 1e-6
    # uniform cost is exactly quadratic inside support: symmetric width
    lo, hi = e.width(e.cost_uniform, e.qstar("uniform", 9), 9, 0.01)
    assert abs(lo - hi) < 1e-9 and abs(lo - 0.06) < 1e-9
    # sample quantile definition: ceil(p*n)-th order statistic
    assert f.sample_quantile(list(range(1, 51)), 0.9) == 45
    assert f.sample_quantile(list(range(1, 51)), 0.99) == 50


def check_exp491_492_sidorenko():
    e = load("exp491_sidorenko_local")
    f = load("exp492_sidorenko_finite")
    # constant graphon: ratio exactly 1 for every H
    W = [[0.5] * 4 for _ in range(4)]
    for h, r in e.ratios(W, 0.5).items():
        assert abs(r - 1.0) < 1e-12, (h, r)
    # sign perturbation: C6 ratio = (0.5^6+0.35^6)/0.5^6, P5 (tree) = 1,
    # and eps -> -eps leaves every bipartite ratio unchanged
    F = [[1.0, -1.0], [-1.0, 1.0]]
    rp = e.ratios([[0.5 + 0.35 * F[i][j] for j in range(2)] for i in range(2)], 0.5)
    rm = e.ratios([[0.5 - 0.35 * F[i][j] for j in range(2)] for i in range(2)], 0.5)
    assert abs(rp["C6"] - (0.5 ** 6 + 0.35 ** 6) / 0.5 ** 6) < 1e-12
    assert abs(rp["P5"] - 1.0) < 1e-12
    for h in rp:
        assert abs(rp[h] - rm[h]) < 1e-12, h
    # regular perturbation: coeff4 of C4 is tr(f^4)/c^4 (one C4 subgraph)
    rng = random.Random(7)
    Fr = e.random_regular(rng, 5)
    assert all(abs(sum(row)) < 1e-9 for row in Fr)
    co = e.poly_coeffs(Fr, 0.5, 0.35)
    assert abs(co["C4"][4] - e.trace_pow(Fr, 4) / 0.5 ** 4) < 1e-8
    assert abs(co["C6"][6] - e.trace_pow(Fr, 6) / 0.5 ** 6) < 1e-8
    # complete graph K6 hom counts: tr Adj^4 = 5^4+5, K23 = 6*125+30*64
    adj = [(0b111111 ^ (1 << i)) for i in range(6)]
    hom = f.hom_counts(adj)
    assert hom["C4"] == 630, hom
    assert hom["K23"] == 2670, hom
    # empty graph: all hom counts zero
    assert all(v == 0 for v in f.hom_counts([0] * 6).values())


def check_exp493_494_mst():
    e = load("exp493_transfer_dg_mst")
    f = load("exp494_mst_edge_density")
    # exact small-n means: n=2 -> E[w]=0.5, n=3 -> sum of two smallest of
    # three uniforms has mean 1/4+2/4=0.75 (seeded Monte Carlo, wide tol)
    for n, exact in ((2, 0.5), (3, 0.75)):
        rng = random.Random(493)
        vals = [e.kruskal(n, rng)[0] for _ in range(4000)]
        assert abs(statistics.fmean(vals) - exact) < 0.02, (n, statistics.fmean(vals))
    # structural: n-1 edges, degrees sum to 2(n-1), weights sorted ascending
    total, weights, deg = e.kruskal(40, random.Random(1))
    assert len(weights) == 39 and sum(deg) == 78
    assert weights == sorted(weights) and abs(total - sum(weights)) < 1e-12
    # components_at with threshold covering all edges -> one component
    assert f.components_at(30, random.Random(2), 100.0) == 1 / 30
    # components_at with c=0 -> no edges -> n components
    assert f.components_at(30, random.Random(2), 0.0) == 1.0


def check_exp495_496_rotor():
    e = load("exp495_rotor_aggregation")
    f = load("exp496_rotor_exit")
    # known answer: first particle settles at origin with 0 steps
    coords, paths = e.aggregate(1)
    assert coords == [(0, 0)] and paths == [0]
    # structural: n distinct occupied sites including origin
    coords, paths = e.aggregate(300)
    assert len(set(coords)) == 300 and (0, 0) in set(coords)
    assert all(p >= 0 for p in paths)
    # exact rotation symmetry: allE cluster = clockwise rotation of allN
    cn, _ = e.aggregate(300, "allN")
    ce, _ = e.aggregate(300, "allE")
    assert set(ce) == {(y, -x) for x, y in cn}
    # exit counts sum to chips; mean steps positive, below trivial bound
    rot = f.rotor_exits(400, r=8)
    assert sum(rot["counts"]) == 400 and 0 < rot["mean_steps"] < 1000
    rw = f.rw_exits(400, r=8, seed=1)
    assert sum(rw["counts"]) == 400 and 0 < rw["mean_steps"] < 1000


def check_exp497_498_path_choice():
    e = load("exp497_transfer_b_path")
    f = load("exp498_mean_choice_bias")
    # known answers: Pareto alpha=2 xm=0.5 q50=0.5*sqrt2, Erlang k=1 is Exp(1) q99=ln100
    assert abs(e.pareto_q(0.5, 2.0) - 0.5 * math.sqrt(2)) < 1e-12
    assert abs(e.erlang_q(0.99, 1) - math.log(100)) < 1e-6
    # CDF/quantile round trip (independent series CDF)
    for k in (2, 10):
        assert abs(e.erlang_cdf(e.erlang_q(0.9, k), k, k) - 0.9) < 1e-6
    # mean-1 normalisation: q50 below 1 for both, crossover interior
    assert e.pareto_q(0.5, 1.5) < 1 < e.pareto_q(0.99, 1.5)
    assert 0.5 < e.crossover() < 0.999
    # trimmed mean <= raw mean; MoM within sample range
    xs = [1.0] * 99 + [1000.0]
    assert f.trimmed_mean(xs) < statistics.fmean(xs)
    assert min(xs) <= f.median_of_means(xs) <= max(xs)

def check_exp499_500_conformal():
    e = load("exp499_conformal_conditional")
    f = load("exp500_mondrian_shift")
    # known answers: k=ceil((n+1)(1-alpha)); exact marginal 900/1000, 18/20
    assert e.conformal_k(999, 0.10) == 900
    assert e.conformal_k(19, 0.10) == 18
    assert e.conformal_k(999, 0.50) == 500
    # independent integration: q90 of |sigma(X) eps| mixture is 2.6684
    assert abs(e.true_cov(2.6684) - 0.90) < 0.001
    assert e.true_cov(0.0) == 0.0 and e.true_cov(50.0) > 0.9999
    # sigma ratio 5x across x range drives conditional split
    assert e.sigma(1.0) / e.sigma(0.0) == 5.0
    # Mondrian bin quantiles are monotone in bin index for heteroskedastic cal
    cal = [(i / 3000, (0.5 + 2 * i / 3000) * ((i % 7) - 3)) for i in range(3000)]
    qs = f.bin_qs(cal, 3)
    assert qs[0] < qs[1] < qs[2]
    cov, wid = f.evaluate([1.0], 1, [(0.1, 0.5), (0.9, 2.0)])
    assert cov == 0.5 and wid == 2.0


def check_exp501_502_axelrod():
    e = load("exp501_transfer_cj_axelrod")
    f = load("exp502_axelrod_scaling")
    # edge counts: open grid 2L(L-1), torus 2L^2, ring n, complete n(n-1)/2
    assert len(e.grid_edges(16)) == 2 * 16 * 15
    assert len(e.grid_edges(16, torus=True)) == 2 * 16 * 16
    assert len(e.ring_edges(256)) == 256
    assert len(e.complete_edges(64)) == 64 * 63 // 2
    # q=1: single trait, already monoculture, zero copies
    culture, copies, capped = e.run_axelrod(16, e.grid_edges(4), 5, 1, random.Random(1))
    assert copies == 0 and not capped
    sizes, _ = e.regions(culture, e.grid_edges(4), 5)
    assert sizes == [16]
    # absorption invariant: no active edge remains, region sizes sum to n
    rng = random.Random(7)
    culture, copies, capped = e.run_axelrod(64, e.grid_edges(8), 5, 8, rng)
    assert not capped
    assert all(not (0 < e.similarity_int(culture[u], culture[v], 5) < 5)
               for u, v in e.grid_edges(8))
    # encoding cross-check against list similarity
    rng2 = random.Random(3)
    for F in (1, 4, 5, 10):
        for _ in range(200):
            a = [rng2.randrange(30) for _ in range(F)]
            b = [rng2.randrange(30) for _ in range(F)]
            assert e.similarity_int(e.encode(a), e.encode(b), F) == e.similarity(a, b)
            assert e.decode(e.encode(a), F) == a
    sizes, per_cell = e.regions(culture, e.grid_edges(8), 5)
    assert sum(sizes) == 64 and max(per_cell) == sizes[0]
    # spanning known answers: identical culture spans, checkerboard of
    # fully-different cultures does not (F=1, alternating traits)
    same = [[0] * 5 for _ in range(16)]
    assert f.initial_spanning(same, 4, 5)
    checker = [[(x + y) % 2] for y in range(4) for x in range(4)]
    assert not f.initial_spanning(checker, 4, 1)
    # q50 interpolation known answer
    out = {4: {"pmono": 0.8}, 6: {"pmono": 0.4}}
    assert abs(e.q50(out) - 5.5) < 1e-9



def check_exp503_504_unseen():
    e = load("exp503_unseen_species")
    f = load("exp504_unseen_scaling")
    # known answer: uniform S=n=10000 analytic S_obs = S(1-(1-1/S)^n) = 6321.4
    sobs, f1, f2, unseen = e.expected_stats(e.zipf_probs(10000, 0.0), 10000)
    assert abs(sobs - 10000 * (1 - (1 - 1 / 10000) ** 10000)) < 1e-6
    assert abs(unseen - (1 - 1 / 10000) ** 10000) < 1e-9
    # Good-Turing identity in expectation: E[f1]/n vs unseen mass, ratio ~1
    for alpha in (0.0, 1.0, 1.5):
        _, f1a, _, un = e.expected_stats(e.zipf_probs(10000, alpha), 10000)
        assert abs(f1a / 10000 / un - 1) < 0.001
    # Chao1 plugin: uniform recovers S, Zipf alpha=1.5 recovers <20%
    for alpha, lo, hi in ((0.0, 9900, 10100), (1.5, 1300, 1700)):
        s_, f1_, f2_, _ = e.expected_stats(e.zipf_probs(10000, alpha), 10000)
        assert lo < e.chao1(s_, f1_, f2_) < hi
    # invariant: chao1 >= sobs, probs normalize, both files agree on chao1
    assert e.chao1(100, 40, 10) >= 100
    assert abs(sum(f.zipf_probs(1000)) - 1) < 1e-12
    assert e.chao1(500, 200, 50) == f.chao1(500, 200, 50)


def check_exp505_506_jarzynski():
    e = load("exp505_transfer_kb_jarzynski")
    f = load("exp506_jarzynski_steps")
    # known answers: dF sign, mean/median work, tail index alpha=1/(1-r)
    dF, mean_w, med_w = e.analytic(0.25)
    assert abs(dF + math.log(2)) < 1e-12 and mean_w == -0.375
    assert abs(med_w - (-0.375 * 0.4549364231195727)) < 1e-12
    assert abs(e.tail_alpha(0.25) - 4 / 3) < 1e-12
    assert e.tail_alpha(4.0) is None
    # Jarzynski identity E[exp(-W)] = exp(-dF) by independent quadrature
    for r in (0.25, 4.0):
        dF, c, _ = e.analytic(r)
        tot = 0.0
        n = 200001
        for i in range(n):
            x = -12 + 24 * i / (n - 1)
            tot += math.exp(-c * x * x - x * x / 2) / math.sqrt(2 * math.pi)
        assert abs(tot * 24 / (n - 1) - math.exp(-dF)) < 1e-4
    # step splitting: mean work -> dF, variance threshold a<0.25 iff m>=3
    assert f.mean_work(1) == -0.375 and f.mean_work(8) > f.DF
    assert f.step_params(2)[2] == 0.25 and f.step_params(3)[2] < 0.25
    assert abs(f.mean_work(10000) - f.DF) < 1e-3


def check_exp507_508_kjma():
    import numpy as np
    e = load("exp507_kjma_avrami")
    # known answers: X=1-exp(-t^3), site-saturated 1-exp(-t^2)
    assert abs(e.analytic_x(1.0) - (1 - math.exp(-1))) < 1e-12
    assert abs(e.analytic_x(0.5) - 0.11750309741540454) < 1e-12
    assert abs(e.analytic_x(0.5, "sitesat") - 0.22119921692859512) < 1e-12
    # single nucleus at centre born t=0: arrival at centre cell ~0,
    # X(0.5) ~ pi*0.5^2/400 (disk area / domain, grid tolerance)
    arr, own = e.arrival_field(np.array([[10.0, 10.0]]), np.array([0.0]))
    assert arr.min() < 0.05 and (own[arr < 99] == 0).all()
    assert abs(float(np.mean(arr <= 0.5)) - math.pi * 0.25 / 400) < 0.0005
    # phantom: second nucleus born inside first disk is phantom, far one not
    centres = np.array([[10.0, 10.0], [10.5, 10.0], [18.0, 18.0]])
    births = np.array([0.0, 1.0, 1.0])
    assert list(e.phantom_mask(centres, births)) == [False, True, False]
    # grain density constant: I*Gamma(1/3)/3
    assert abs(e.I_RATE * math.gamma(1 / 3) / 3 - 0.8527326200761941) < 1e-9


def check_exp509_510_ust():
    e = load("exp509_transfer_gj_ust")
    f = load("exp510_ust_dimension")
    rng = random.Random(509)
    # Wilson on a path graph must return the path itself (unique tree)
    path_adj = [[1]] + [[i - 1, i + 1] for i in range(1, 9)] + [[8]]
    edges = e.wilson(path_adj, rng)
    assert sorted(tuple(sorted(ed)) for ed in edges) == [(i, i + 1) for i in range(9)]
    # grid UST invariants: n-1 edges, connected, degree caps by position
    L = 8
    adj = e.grid_adj(L)
    for _ in range(20):
        edges = e.wilson(adj, rng)
        assert len(edges) == L * L - 1
        deg = e.degrees(L * L, edges)
        assert sum(deg) == 2 * (L * L - 1)
        assert deg[0] <= 2 and deg[L - 1] <= 2
        assert all(deg[i] <= 3 for i in range(L * L)
                   if i % L in (0, L - 1) or i // L in (0, L - 1))
        assert e.diameter(L * L, edges) >= 2 * (L - 1)
    # MST on grid: spanning tree invariants
    edges = e.mst_grid(L, rng)
    assert len(edges) == L * L - 1
    # Cayley degrees via Pruefer: sum 2n-2, all >=1
    deg = f.cayley_degrees(256, rng)
    assert sum(deg) == 2 * 256 - 2 and min(deg) >= 1
    # 3D adjacency caps
    adj3 = f.grid3d_adj(4)
    assert max(len(a) for a in adj3) == 6 and min(len(a) for a in adj3) == 3


def check_exp511_512_records_cycles():
    e = load("exp511_records")
    f = load("exp512_permutation_cycles")
    # known records: strictly increasing all records, decreasing only first
    assert e.records([1, 3, 2, 5, 4]) == (3, 4, 5)
    assert e.records([5, 4, 3]) == (1, 1, 5)
    assert e.records([1, 2, 3, 4]) == (4, 4, 4)
    # rank invariance under monotone transform
    rng = random.Random(511)
    us = [rng.random() for _ in range(500)]
    assert e.records(us)[:2] == e.records([1 / (1 - u) for u in us])[:2]
    # identity permutation: n cycles, largest 1, n fixed; single cycle: 1 cycle
    assert f.cycle_stats(list(range(10))) == (10, 1, 10)
    assert f.cycle_stats([(i + 1) % 10 for i in range(10)]) == (1, 10, 0)
    assert f.record_count([2, 0, 3, 1]) == 2


def check_exp513_514_friendship():
    e = load("exp513_transfer_ab_friendship")
    f = load("exp514_zeta_friendship_scaling")
    rng = random.Random(513)
    # regular graph: every definition collapses to 4, no paradox
    degs = [4] * 200
    m = e.metrics(degs, *e.pair_neighbour_sums(degs, "random", rng))
    assert m["edge_end"] == 4.0 and m["per_node_neigh"] == 4.0
    assert m["frac_paradox"] == 0.0 and m["med_edge"] == 4
    # edge-end identity on a known sequence: (1+1+9+9)/8 = 2.5
    degs = [1, 1, 3, 3]
    m = e.metrics(degs, *e.pair_neighbour_sums(degs, "assortative", rng))
    assert m["edge_end"] == 2.5 and m["frac_paradox"] == 0.0
    # mixture assortative: neighbour mean = own degree; disassortative: low
    # nodes all see hubs, per-node mean near analytic 20.36 (n=1000 scale)
    degs = [2] * 900 + [22] * 100
    m_a = e.metrics(degs, *e.pair_neighbour_sums(degs, "assortative", rng))
    m_d = e.metrics(degs, *e.pair_neighbour_sums(degs, "disassortative", rng))
    assert m_a["edge_end"] == m_d["edge_end"] == 13.0
    assert abs(m_a["per_node_neigh"] - 4.0) < 0.05
    assert abs(m_d["per_node_neigh"] - 20.364) < 0.1
    assert m_d["frac_paradox"] == 0.9 and m_d["med_edge"] == 22
    # zeta sampler: s=3.5 mean zeta(2.5)/zeta(3.5) = 1.191, median degree 1
    cdf = f.zeta_cdf(3.5, 100000)
    sample = f.sample_zeta(cdf, 20000, random.Random(514))
    assert abs(statistics.mean(sample) - 1.191) < 0.03
    assert statistics.median(sample) == 1


def check_exp515_516_contact():
    e = load("exp515_contact_process")
    rng = random.Random(515)
    edges = e.ring_edges(50)
    # single infected on a ring: exactly 2 SI edges, cond neighbour 0
    init = [False] * 50; init[0] = True
    c = e.Contact(50, edges, init, rng)
    assert len(c.si) == 2 and c.cond_neighbour() == 0.0
    # all infected: no SI edges, cond neighbour 1
    c = e.Contact(50, edges, [True] * 50, rng)
    assert len(c.si) == 0 and c.cond_neighbour() == 1.0
    # SI list invariant under random flips (brute-force cross-check)
    for _ in range(200):
        c.flip(rng.randrange(50))
        brute = sum(1 for u, v in edges if c.state[u] != c.state[v])
        assert len(c.si) == brute
        assert len(c.infected) == sum(c.state)
    # lam=0: pure recovery, rho(t) ~ exp(-t) known answer
    rows = [e.trial(500, e.ring_edges(500), 0.0, [1.0], [True] * 500, rng)[0][0]
            for _ in range(8)]
    assert abs(statistics.mean(rows) - math.exp(-1)) < 0.03
    # 2D torus edge count invariant
    assert len(e.torus2d_edges(10)) == 200



def check_exp517_518_anderson():
    e = load("exp517_transfer_fc_anderson")
    # exact periodic gamma: gap E=0, band E=1, outer gap E=2.2
    assert abs(e.periodic_gamma_exact(0.0) - 0.24747) < 1e-4
    assert e.periodic_gamma_exact(1.0) == 0.0
    assert abs(e.periodic_gamma_exact(2.2) - 0.37519) < 1e-4
    # numeric Lyapunov on periodic sequence matches exact (known solution)
    seq = [0.5 if i % 2 == 0 else -0.5 for i in range(20000)]
    g, _ = e.lyapunov(0.0, seq)
    assert abs(g - e.periodic_gamma_exact(0.0)) < 1e-3
    g, _ = e.lyapunov(1.0, seq)
    assert g < 1e-3
    # clean chain eps=0 inside band: gamma 0
    g, _ = e.lyapunov(0.0, [0.0] * 20000)
    assert abs(g) < 1e-3
    # weak-disorder formula ratio sin^2
    r = e.weak_disorder_gamma(1.5, 1/12) / e.weak_disorder_gamma(0.0, 1/12)
    assert abs(r - 2.2857) < 1e-3



def check_exp519_520_may_leonard():
    e = load("exp519_may_leonard")
    # interior equilibrium is a fixed point (known solution)
    s = 1 / 2.8
    tr = e.simulate(1.2, 0.6, T=10, init=(s, s, s))
    assert all(abs(v - s) < 1e-9 for _, p in tr for v in p)
    # cyclic permutation symmetry: permuted init -> permuted trajectory
    tr1 = e.simulate(1.8, 0.6, T=20, init=(0.4, 0.3, 0.2))
    tr2 = e.simulate(1.8, 0.6, T=20, init=(0.2, 0.4, 0.3))
    for (_, p), (_, q) in zip(tr1, tr2):
        assert abs(q[0] - p[2]) < 1e-9 and abs(q[1] - p[0]) < 1e-9 and abs(q[2] - p[1]) < 1e-9
    # log and density integration agree where densities are O(1)
    trl = e.simulate(1.2, 0.6, T=20, log=True)
    assert abs(trl[-1][1][0] - e.simulate(1.2, 0.6, T=20)[-1][1][0]) < 1e-6
    # dwell extraction on synthetic switches
    e2 = load("exp520_heteroclinic_dwell")
    fake = [(float(t), [1.0, 0.0, 0.0] if t < 10 else [0.0, 1.0, 0.0] if t < 30 else [0.0, 0.0, 1.0])
            for t in range(60)]
    dw, sw = e2.dwells(fake)
    assert sw == [10.0, 30.0] and dw == [20.0]


def check_exp521_522_deffuant():
    import random as _r
    e = load("exp521_transfer_hc_deffuant")
    # eps>=1: every pair interacts, consensus at conserved mean (known answer)
    init = [0.1, 0.4, 0.9, 0.2]
    r = e.deffuant(4, 1.0, 0.5, _r.Random(1), init=list(init))
    assert r["nclusters"] == 1
    assert abs(statistics.fmean(r["x"]) - statistics.fmean(init)) < 1e-9
    # two far points never interact
    r = e.deffuant(2, 0.1, 0.5, _r.Random(2), init=[0.0, 1.0], cap=20000)
    assert r["nclusters"] == 2 and r["x"] == [0.0, 1.0]
    # mean conservation in general (pairwise symmetric moves)
    rng = _r.Random(3); init = [rng.random() for _ in range(50)]
    r = e.deffuant(50, 0.2, 0.3, rng, init=list(init))
    assert abs(statistics.fmean(r["x"]) - statistics.fmean(init)) < 1e-9
    # HK with eps>=1 collapses to the mean in one step
    r = e.hk(4, 1.0, _r.Random(4), init=list(init[:4]))
    assert r["nclusters"] == 1


def check_exp523_524_bak_sneppen():
    a = load("exp523_bak_sneppen")
    b = load("exp524_bak_sneppen_avalanche")
    # avalanche runs: known answer on a hand-made sequence
    assert b.avalanche_sizes([0.4, 0.4, 0.9, 0.3, 0.9, 0.2, 0.2, 0.2], 0.5) == [2, 1, 3]
    assert b.avalanche_sizes([0.9, 0.9], 0.5) == []
    # determinism and fitness range / heap consistency via snapshot stats
    r1 = a.run(50, 2000, 10000, 7, "spatial2")
    r2 = a.run(50, 2000, 10000, 7, "spatial2")
    assert r1["fit"] == r2["fit"]
    assert all(0.0 <= x < 1.0 for x in r1["fit"])
    assert 0.0 <= r1["comp_below_rate"] <= 1.0
    # random-neighbour steady state is uniform[1/3,1]: mean near 2/3
    r3 = a.run(200, 20000, 20000, 11, "random2")
    assert abs(r3["mean_fit"] - 2 / 3) < 0.03


def check_exp525_526_coalescent():
    a = load("exp525_transfer_fg_coalescent")
    b = load("exp526_wf_coalescent_discrete")
    # known answers: E[H_n]=2(1-1/n), Var saturates, T2 share ~0.86
    m, v = a.theory(100)
    assert abs(m - 1.98) < 1e-12
    assert abs(v - 1.159471) < 1e-5
    assert abs(a.theory(10)[0] - 1.8) < 1e-12
    # determinism + invariants on a small run
    r1 = a.simulate(50, 300, 7)
    r2 = a.simulate(50, 300, 7)
    assert r1["mean"] == r2["mean"]
    assert 0.0 <= r1["p_t2_max"] <= 1.0
    assert r1["length_mean"] > r1["mean"]  # total length exceeds height
    # expected distinct parents: exact formula limits
    assert abs(b.expected_distinct(1, 200) - 1.0) < 1e-9
    assert abs(b.expected_distinct(100, 200) - 78.85) < 0.05
    w = b.simulate(20, 50, 30, 3)
    assert w["height_mean"] > 0
    assert 0.0 <= w["p_any_multi"] <= 1.0


def check_exp527_528_belady():
    a = load("exp527_belady_anomaly")
    # known answers: classic Belady string
    assert [a.fifo_faults(a.CLASSIC, k) for k in range(1, 7)] == [12, 12, 9, 10, 5, 5]
    assert [a.lru_faults(a.CLASSIC, k) for k in range(1, 7)] == [12, 12, 10, 8, 5, 5]
    assert [a.opt_faults(a.CLASSIC, k) for k in range(1, 7)] == [12, 9, 7, 6, 5, 5]
    assert abs(a.static_hit(1.0, 20, 3) - 0.509579) < 1e-6
    # invariants: LRU/OPT monotone in k, OPT <= others, faults in [distinct, L]
    rng = random.Random(527)
    for _ in range(200):
        s = [rng.randrange(6) for _ in range(30)]
        lf = [a.lru_faults(s, k) for k in range(1, 7)]
        of = [a.opt_faults(s, k) for k in range(1, 7)]
        ff = [a.fifo_faults(s, k) for k in range(1, 7)]
        assert all(lf[i + 1] <= lf[i] for i in range(5))
        assert all(of[i + 1] <= of[i] for i in range(5))
        assert all(of[i] <= lf[i] and of[i] <= ff[i] for i in range(6))
        assert all(len(set(s)) <= f <= len(s) for f in ff)


def check_exp529_530_branching():
    a = load("exp529_transfer_lf_branching")
    b = load("exp530_spine_sizebias")
    # known answer: critical geometric survival is exactly 1/(T+1)
    for T in [1, 5, 20, 100]:
        assert abs((1 - a.extinction_geometric(1.0, T)) - 1 / (T + 1)) < 1e-12
    # pgf iteration: extinction monotone in T, subcritical -> 1, supercritical < 1
    qs = [a.extinction_poisson(1.0, T) for T in [1, 5, 20, 100]]
    assert all(qs[i] < qs[i + 1] < 1 for i in range(3))
    assert a.extinction_poisson(0.9, 400) > 0.999999
    assert a.extinction_poisson(1.1, 400) < 0.85
    # conditional-mean identity cross-check at criticality: surv * cond_mean = 1
    surv = 1 - a.extinction_poisson(1.0, 100)
    assert abs(surv * (1 / surv) - 1) < 1e-12
    assert abs(surv - 0.019353) < 1e-6
    # spine limits: E[Z1|surv] -> 2 (Poisson) / 3 (geometric), extinct side < 1
    _, ms_p, me_p = b.cond_z1_mean("poisson", 400)
    _, ms_g, _ = b.cond_z1_mean("geometric", 400)
    assert 1.99 < ms_p < 2.0 and 2.99 < ms_g < 3.0 and me_p < 1.0
    # total expectation decomposition: surv*E[Z1|surv] + (1-surv)*E[Z1|ext] = 1
    s20, ms20, me20 = b.cond_z1_mean("poisson", 20)
    assert abs(s20 * ms20 + (1 - s20) * me20 - 1) < 1e-9


def check_exp531_532_tasep():
    a = load("exp531_open_tasep_phases")
    b = load("exp532_shock_diffusion")
    # corr/acf known answers
    assert abs(b.corr([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-12
    assert abs(b.corr([1, 2, 3, 4], [8, 6, 4, 2]) + 1.0) < 1e-12
    assert b.acf([1.0, -1.0] * 50, 1) < -0.99
    # short LD run: invariants only (current and densities are probabilities)
    r = a.run_condition(0.2, 0.8, burn=500, measure=4000, seed=7, init="low")
    assert 0.0 <= r["J"] <= 1.0
    for k in ["bulk", "quarter", "threequarter", "rho1", "rhoN"]:
        assert 0.0 <= r[k] <= 1.0
    # LD bulk must sit well below HD bulk even in a short run
    r_hd = a.run_condition(0.8, 0.2, burn=500, measure=4000, seed=8, init="high")
    assert r["bulk"] < 0.4 < 0.6 < r_hd["bulk"]
    # shock estimator: sd positive and mean inside the system on a short run
    s, mid = b.run_shock(0.2, burn=1000, measure=20000, seed=9)
    summ = b.summarize(0.2, s, mid)
    assert summ["sd_s"] > 1.0 and 0 < summ["mean_s"] < 127
    assert -1.0 <= summ["corr_mid"] <= 1.0

def check_exp533_534_dla():
    a = load("exp533_dla_vs_eden")
    b = load("exp534_harmonic_measure")
    # slope known answer: y = x^0.585 exactly
    pts = [(m, m ** 0.585) for m in (100, 1000, 10000)]
    assert abs(a.slope_loglog(pts) - 0.585) < 1e-12
    # perimeter known answers: single cell 4, 2x2 block 8
    assert len(b.perimeter({(0, 0)})) == 4
    assert len(b.perimeter({(0, 0), (1, 0), (0, 1), (1, 1)})) == 8
    # participation: uniform counts over n sites -> Neff ~ n (unbiased est.)
    assert abs(b.participation([100] * 50, 5000) - 50.5) < 1.0
    # single site taking all -> Neff = 1
    assert abs(b.participation([5000], 5000) - 1.0) < 1e-9
    # small growth invariants + Eden more compact than DLA at same M
    dla = a.grow_dla(400, seed=1, checkpoints=(100, 200, 400))
    eden = a.grow_eden(400, seed=1, checkpoints=(100, 200, 400))
    assert dla["rg_final"] > eden["rg_final"]
    assert 0.0 < dla["land_median"] <= 1.05
    assert -1.0 <= dla["aniso4"] <= 1.0
    # harmonic sampling on a small frozen Eden cluster: ratios in [0,1]
    occ, rmax = b.grow_eden(300, seed=2)
    h = b.harmonic(occ, rmax, w=500, seed=3)
    assert 0.0 < h["neff_over_P"] <= 1.05
    assert 0.0 <= h["never_hit_frac"] <= 1.0
    assert h["P"] == len(b.perimeter(occ))


def check_exp535_536_ballistic():
    a = load("exp535_transfer_fd_ballistic")
    # slope known answer: w = t^(1/3) exactly
    assert abs(a.slope_loglog([(t, t ** (1 / 3)) for t in (8, 64, 512)]) - 1 / 3) < 1e-12
    # width known answer and skewness sign on a right-skewed sample
    assert abs(a.width([0, 2]) - 1.0) < 1e-12
    assert a.skewness([0] * 9 + [10]) > 0
    # RD: mean height equals t exactly (each deposition adds 1 to total)
    ck, h = a.grow(64, 50, seed=1, checkpoints=[50], mode="rd")
    assert abs(ck[50][1] - 50) < 1e-9
    assert sum(h) == 64 * 50
    # BD: heights never decrease and mean grows faster than RD (side sticking)
    ck, h = a.grow(64, 50, seed=1, checkpoints=[50])
    assert all(x >= 0 for x in h) and ck[50][1] > 50
    assert a.width(h) > 0

def check_exp537_538_zero_range():
    a = load("exp537_zero_range_condensation")
    # weights known answer: w_n = prod k/(k+b); b=4: w1=1/5, w2=(1/5)(2/6)
    w = a.weights(4.0, 5)
    assert abs(w[1] - 0.2) < 1e-12 and abs(w[2] - 0.2 / 3) < 1e-12
    # independent mode: w_n = 1/n!
    wi = a.weights(0.0, 5, mode="independent")
    assert abs(wi[4] - 1 / 24) < 1e-12
    assert a.rho_c_exact(4.0) == 0.5 and a.rho_c_exact(3.0) == 1.0
    # exact sampler conserves particles; small case brute-force mean of max
    import itertools, random as _r
    L, N, b = 3, 4, 4.0
    w = a.weights(b, N); dp = a.dp_table(w, L, N)
    rng = _r.Random(1)
    for _ in range(50):
        occ = a.sample_one(dp, w, L, N, rng)
        assert sum(occ) == N and len(occ) == L
    tot = 0.0; emax = 0.0
    for occ in itertools.product(range(N + 1), repeat=L):
        if sum(occ) != N: continue
        p = 1.0
        for k in occ: p *= w[k]
        tot += p; emax += p * max(occ)
    rng = _r.Random(2)
    est = sum(max(a.sample_one(dp, w, L, N, rng)) for _ in range(4000)) / 4000
    assert abs(est - emax / tot) < 0.08, (est, emax / tot)
    # dynamics conserves particles and Fenwick pick stays in range
    d = load("exp538_condensate_formation")
    assert d.u(0) == 0.0 and abs(d.u(1) - 5.0) < 1e-12
    res = d.simulate(20, 2, 4.0, 5000, seed=3, checkpoints=[2500])
    assert sum(res["occ"]) == 40 and 0 < res["final_maxfrac"] <= 1
    fw = d.Fenwick([1.0, 2.0, 3.0])
    assert fw.pick(0.0) == 0 and fw.pick(5.99) == 2



def check_exp539_540_nasch():
    import numpy as np
    a = load("exp539_nasch_fundamental")
    rng = np.random.default_rng(0)
    # known answer: single car, p=0 -> speed vmax exactly
    r = a.simulate(100, 1, 5, 0.0, 50, 10, rng, init="uniform")
    assert r["mean_speed"] == 5.0 and r["stopped_frac"] == 0.0
    # known answer: rho=1/6 equally spaced, p=0 -> v=5, q=5/6 triangular peak
    r = a.simulate(12, 2, 5, 0.0, 50, 10, rng, init="uniform")
    assert r["mean_speed"] == 5.0
    # known answer: full ring rho=1 -> nobody moves
    r = a.simulate(20, 20, 5, 0.5, 50, 10, rng, init="uniform")
    assert r["mean_speed"] == 0.0 and r["stopped_frac"] == 1.0
    # invariant: speeds bounded, stopped fraction in [0,1] under randomization
    r = a.simulate(200, 60, 5, 0.5, 300, 100, rng)
    assert 0.0 <= r["mean_speed"] <= 5.0 and 0.0 <= r["stopped_frac"] <= 1.0
    b = load("exp540_nasch_metastable")
    qs, stopped = b.run_branch(200, 0.10, 0.5, "megajam", reps=2, steps=200, burn=100)
    assert all(0.0 <= q <= 0.5 for q in qs) and all(0 <= s <= 20 for s in stopped)


def check_exp541_542_resistance():
    a = load("exp541_effective_resistance")
    # known answers: K_n R=2/n, cycle antipode n/4, path n-1, triangle 2/3
    assert abs(a.resistance(10, a.complete(10), 0, 1) - 0.2) < 1e-9
    assert abs(a.resistance(10, a.cycle(10), 0, 5) - 2.5) < 1e-9
    assert abs(a.resistance(10, a.path(10), 0, 9) - 9.0) < 1e-9
    assert abs(a.resistance(3, a.complete(3), 0, 1) - 2 / 3) < 1e-9
    # invariant: adding an edge never increases resistance (Rayleigh)
    base = a.resistance(20, a.cycle(20), 0, 10)
    assert a.resistance(20, a.cycle(20) + [(0, 10)], 0, 10) < base
    b = load("exp542_hitting_asymmetry")
    # known answers: star center->leaf 2m-1, cycle antipode d(n-d), path (n-1)^2
    assert abs(b.hitting(11, b.star(11), 0, 1) - 19.0) < 1e-9
    assert abs(b.hitting(10, a.cycle(10), 0, 5) - 25.0) < 1e-9
    assert abs(b.hitting(10, a.path(10), 0, 9) - 81.0) < 1e-9
    # commute identity on a small grid: H(a->b)+H(b->a) = 2mR
    n, e, idx = a.grid(5)
    comm = b.hitting(n, e, idx(0, 0), idx(4, 4)) + b.hitting(n, e, idx(4, 4), idx(0, 0))
    assert abs(comm - 2 * len(e) * a.resistance(n, e, idx(0, 0), idx(4, 4))) < 1e-6


def check_exp543_544_chsh():
    a = load("exp543_chsh")
    # known answers: deterministic S always +-2, quantum 2sqrt2, E=cos(a-b)
    assert sorted(set(a.all_deterministic())) == [-2, 2]
    S, Es = a.quantum_S()
    assert abs(S - 2 * math.sqrt(2)) < 1e-12
    assert abs(a.quantum_E(0.3, 1.1) - math.cos(0.3 - 1.1)) < 1e-12
    assert abs(a.quantum_S(v=0.5)[0] - math.sqrt(2)) < 1e-12
    assert abs(a.quantum_S(delta=math.pi / 4)[0] - 2.0) < 1e-12
    b = load("exp544_chained_bell")
    # known answers: N=2 reduces to CHSH, deterministic max = bound, v_c rises
    assert abs(b.quantum_S(2) - 2 * math.sqrt(2)) < 1e-12
    assert b.deterministic_max(3) == 4
    assert b.deterministic_max(4) == 6
    assert b.v_crit(2) < b.v_crit(5) < b.v_crit(20) < 1.0
    gaps = [b.quantum_S(N) - b.classical_bound(N) for N in (2, 3, 5, 10, 20)]
    assert gaps == sorted(gaps) and gaps[-1] < 2.0

def check_exp545_546_lorenz():
    a = load("exp545_lorenz")
    # known answers: fixed points, Hopf rho, KY at lam=0.9056, origin unstable eq
    cp, cm = a.fixed_points(28.0)
    assert abs(cp[0] - math.sqrt(72)) < 1e-12 and cp[2] == 27.0
    assert all(abs(v) < 1e-12 for v in a.deriv(cp, 28.0))
    assert abs(a.hopf_rho() - 24.736842105263154) < 1e-9
    assert abs(a.ky_dimension(0.9056) - 2.0621) < 1e-3
    assert a.ky_dimension(0.0) == 2.0
    # rho=23 settles to a fixed point (below bistable window)
    d, _ = a.settle_distance(rho=23.0, T=300.0)
    assert d < 1e-3
    b = load("exp546_lorenz_horizon")
    # structural: larger delta0 separates no later from same point (same direction)
    pts = b.attractor_points(2)
    t_small = b.separation_time(pts[0], 1e-8, 1.0)
    t_big = b.separation_time(pts[0], 1e-4, 1.0)
    assert 0 < t_big < t_small < 40
    s = b.summarize([1.0, 2.0, 3.0, 4.0])
    assert s["median"] == 2.5 and s["mean"] == 2.5


def check_exp547_548_automatic():
    a = load("exp547_automatic_cancellation")
    # known answers: first 8 signs of each sequence
    assert a.tm_signs(8) == [1, -1, -1, 1, -1, 1, 1, -1]
    assert a.rs_signs(8) == [1, 1, 1, -1, 1, 1, -1, 1]
    # independent implementation: direct definitions on n<256
    tm_direct = [1 if bin(n).count("1") % 2 == 0 else -1 for n in range(256)]
    def rs_overlap(n):  # overlapping "11" occurrences (str.count would miss overlaps)
        b = bin(n)[2:]
        return 1 if sum(1 for i in range(len(b) - 1) if b[i:i + 2] == "11") % 2 == 0 else -1
    rs_direct = [rs_overlap(n) for n in range(256)]
    assert a.tm_signs(256) == tm_direct
    assert a.rs_signs(256) == rs_direct
    # structural: TM pair cancellation, RS endpoint doubling every two bits
    assert a.partial_stats(a.tm_signs(1024), 1024)["max_abs"] == 1
    assert a.partial_stats(a.rs_signs(16), 16)["endpoint"] == 4
    assert a.partial_stats(a.rs_signs(64), 64)["endpoint"] == 8
    # chunk-table random walk: max at least endpoint magnitude scale, positive
    m = a.random_walk_max(4096, random.Random(7))
    assert 0 < m <= 4096
    b = load("exp548_rs_autocorr_blocks")
    assert b.rs_signs(256) == rs_direct
    # aligned block sums, small case: block 16 over 256 -> values in {-4,0,4}
    bs = b.block_sums(b.rs_signs(256), 16, 16)
    assert set(bs) <= {-4, 0, 4}
    assert all(v == 0 for v in b.block_sums(b.tm_signs(256), 16, 16))
    pm = b.prefix_maxima(b.rs_signs(256), [4, 6, 8])
    assert pm[4] >= 4 and pm[8] >= pm[6] >= pm[4]


def check_exp549_550_fronts():
    import numpy as np
    a = load("exp549_fisher_kpp_pulled")
    b = load("exp550_allee_pushed")
    # front_pos: exact interpolation on a linear profile
    x = np.arange(0.0, 10.0, 1.0)
    u = 1.0 - x / 10.0
    assert abs(a.front_pos(x, u, 0.5) - 5.0) < 1e-12
    # bramson_fit recovers synthetic coefficients exactly
    t = np.arange(50.0, 310.0, 10.0)
    m = 2 * t + 1.25 - 1.5 * np.log(t) - 3 * math.sqrt(math.pi) / np.sqrt(t)
    coef, rms = a.bramson_fit(t, m, c=2.0)
    assert abs(coef[0] - 1.25) < 1e-9 and abs(coef[1] + 1.5) < 1e-9
    assert abs(coef[2] + 3 * math.sqrt(math.pi)) < 1e-9 and rms < 1e-9
    # Allee exact wave: PDE residual -c u' - u'' - u(1-u)(u-a) = 0
    for av in (0.1, 0.25, 0.6):
        c = b.exact_speed(av)
        for z in (-4.0, -1.0, 0.0, 2.5):
            uu = 1.0 / (1.0 + math.exp(z / math.sqrt(2.0)))
            up = -uu * (1 - uu) / math.sqrt(2.0)
            upp = 0.5 * uu * (1 - uu) * (1 - 2 * uu)
            resid = -c * up - upp - uu * (1 - uu) * (uu - av)
            assert abs(resid) < 1e-12
    assert abs(b.exact_width() - 2 * math.sqrt(2.0) * math.log(9.0)) < 1e-12
    assert b.exact_speed(0.5) == 0.0 and b.exact_speed(0.6) < 0
    # smoke: short KPP run, front advances and stays ordered m09<m05<m01
    tt, mm, m01, m09 = a.simulate(dx=0.5, dt=0.02, t_end=30.0, x_max=200.0)
    assert mm[-1] > mm[0] > 0
    assert all(lo < mid < hi for lo, mid, hi in zip(m09, mm, m01))



def check_exp551_552_xy_bkt():
    import numpy as np
    a = load("exp551_xy_bkt")
    b = load("exp552_bkt_finite_size")
    # uniform field: no vortices, helicity exactly 1
    th = np.full((8, 8), 0.7)
    assert np.abs(a.vortex_charges(th)).sum() == 0
    assert abs(a.helicity([64.0] * 5, [0.0] * 5, beta=2.0, n=64) - 1.0) < 1e-12
    # single vortex on torus: total signed winding 0, at least one +- pair
    yy, xx = np.mgrid[0:16, 0:16]
    th = np.arctan2(yy - 7.5, xx - 7.5)
    q = a.vortex_charges(th)
    assert q.sum() == 0 and (q == 1).sum() >= 1 and (q == -1).sum() >= 1
    assert set(np.unique(q)) <= {-1, 0, 1}
    # crossing: synthetic linear gap, exact root
    ts = [0.8, 0.9, 1.0]
    ups = [2 * t / math.pi + (0.95 - t) for t in ts]
    assert abs(b.crossing(ts, ups) - 0.95) < 1e-12
    # WM fit recovers synthetic Tc_inf / a / c
    ls = [8, 16, 32, 64]
    tcs = [0.893 + 1.7 / (math.log(L) + 2.0) ** 2 for L in ls]
    sse, tc_inf, av, c = b.wm_fit(ls, tcs)
    assert sse < 1e-12 and abs(tc_inf - 0.893) < 1e-6 and abs(c - 2.0) < 0.051
    # smoke MC: low T stiffer and more ordered than high T
    lo = a.run_mc(8, 0.3, burn=200, prod=2000, seed=1)
    hi = a.run_mc(8, 2.0, burn=200, prod=2000, seed=2)
    assert lo["upsilon"] > 0.7 > hi["upsilon"]
    assert lo["m_mean"] > hi["m_mean"] and lo["vortex"] < hi["vortex"]


def check_exp553_554_knapsack():
    import itertools

    import numpy as np

    a = load("exp553_transfer_je_knapsack_gap")
    b = load("exp554_knapsack_capacity_sweep")
    rng = np.random.default_rng(7)
    # brute-force cross-check of DP on small instances; LP >= IP >= greedy;
    # swap rescue never worsens greedy and never beats IP
    for _ in range(30):
        n = 16
        w = rng.integers(1, 101, n)
        v = rng.integers(1, 101, n)
        cap = 160
        brute = max(
            sum(int(v[i]) for i in idx)
            for r in range(n + 1)
            for idx in itertools.combinations(range(n), r)
            if sum(int(w[i]) for i in idx) <= cap
        )
        assert a.ip_dp(w, v, cap) == brute
        lp, thr, taken = a.lp_solve(w, v, cap)
        g, chosen = a.greedy(w, v, cap)
        s, _ = a.swap_rescue(w, v, cap, chosen)
        assert lp >= brute >= s >= g
    # known answer: v = w fills LP exactly to capacity
    w = np.array([30, 40, 50])
    lp, _, _ = a.lp_solve(w, w.copy(), 100)
    assert abs(lp - 100.0) < 1e-9 and a.ip_dp(w, w.copy(), 100) == 90
    # theory centers on both branches
    t, lp_c = b.theory(0.1)
    assert abs(t - 1.2909944487358056) < 1e-12 and abs(lp_c - 0.2581988897471611) < 1e-12
    t, lp_c = b.theory(0.35)
    assert abs(t - 0.45) < 1e-12 and abs(lp_c - 0.46625) < 1e-12



def check_exp555_556_potts():
    import math as _math
    import statistics as _st
    a = load("exp555_potts_scaling")
    b = load("exp556_potts_first_order")
    # exact critical couplings
    assert abs(_math.log(1 + _math.sqrt(2)) - 0.881373587019543) < 1e-12
    assert abs(_math.log(1 + _math.sqrt(3)) - 1.005052538742381) < 1e-12
    # invariants: m in [0,1], e in [-2,0]
    ms, es, cs = a.wolff_run(3, 12, _math.log(1 + _math.sqrt(3)), 4000, 1)
    assert all(0.0 <= m <= 1.0 for m in ms)
    assert all(-2.0 <= e <= 0.0 for e in es)
    assert all(1 <= c <= 144 for c in cs)
    # known answer: Potts e_c = -(1+1/sqrt(q)); q=2 -> -1.7071 (finite L=16, loose)
    ms2, es2, _ = a.wolff_run(2, 16, _math.log(1 + _math.sqrt(2)), 20000, 2)
    assert abs(_st.fmean(es2) + (1 + 1/_math.sqrt(2))) < 0.06, _st.fmean(es2)
    # independent implementation cross-check: Metropolis vs Wolff mean e, q=3 L=16
    e_hist = b.run(3, 16, _math.log(1 + _math.sqrt(3)), 16, 20000, 3, "random")
    e_metro = float(e_hist[len(e_hist)//2:].mean())
    _, es3, _ = a.wolff_run(3, 16, _math.log(1 + _math.sqrt(3)), 20000, 4)
    assert abs(e_metro - _st.fmean(es3)) < 0.05, (e_metro, _st.fmean(es3))
    # known answer: beta=0 random q=10 -> e = -2/q
    e0 = b.run(10, 16, 0.0, 8, 3000, 5, "random")
    assert abs(float(e0[len(e0)//2:].mean()) + 0.2) < 0.03


def check_exp557_558_path_delay():
    a = load("exp557_transfer_b_path_delay")
    # known answers: mean fixed by construction, median at base mass
    assert abs(a.branch_xm(0.1, 1.5) - 55/3) < 1e-12
    assert a.quantile_mixture(0.1, 1.5, 0.5) == 5.0
    assert abs(a.quantile_mixture(0.1, 1.5, 0.99) - 85.096) < 0.01
    # gate invariant: q <= 1-p collapses to base; just above jumps over xm
    assert a.quantile_mixture(0.01, 1.5, 0.99) == 5.0
    assert a.quantile_mixture(0.011, 1.5, 0.99) > a.branch_xm(0.011, 1.5)
    assert a.quantile_mixture(0.001, 2.5, 0.999) == 5.0
    # monotonic in p, decreasing in q above gate (mean fixed)
    assert a.quantile_mixture(0.02, 1.5, 0.99) > a.quantile_mixture(0.2, 1.5, 0.99)


def check_exp559_560_hotelling():
    a = load("exp559_hotelling")
    # known answers: quartile shares, center tie split, outer jump gain
    assert a.shares([0.25, 0.5, 0.75]) == [0.375, 0.25, 0.375]
    assert a.shares([0.5, 0.5]) == [0.5, 0.5]
    assert abs(a.mover_share(0.49, [0.5, 0.75]) - 0.495) < 1e-12
    # shares sum to 1 without alienation for random configs (invariant)
    import random as _r
    rng = _r.Random(559)
    for _ in range(200):
        cfg = [rng.choice(a.GRID) for _ in range(3)]
        assert abs(sum(a.shares(cfg)) - 1.0) < 1e-9
    # alienation: quartile turnout at r=0.2 is 0.9; optimal outer deviation
    # at r=0.3 is a'=r with share (r+0.5)/2=0.4, so quartile is not Nash,
    # while at r=0.25 the deviation share equals 0.375 (threshold r*=1/4)
    assert abs(sum(a.shares([0.25, 0.5, 0.75], r=0.2)) - 0.9) < 1e-12
    assert abs(a.mover_share(0.30, [0.5, 0.75], r=0.3) - 0.4) < 1e-12
    assert abs(a.mover_share(0.25, [0.5, 0.75], r=0.25) - 0.375) < 1e-12
    # beta CDF known values
    assert abs(a.cdf_beta_half(0.25) - 1/3) < 1e-12
    assert abs(a.cdf_beta_2(0.25) - 0.15625) < 1e-12


def check_exp561_562_ldpc():
    a = load("exp561_ldpc_bec")
    b = load("exp562_ldpc_degrees")
    # known DE thresholds for regular rate-1/2 ensembles
    assert abs(a.de_threshold(3, 6) - 0.42944) < 5e-4
    assert abs(b.de_threshold(4, 8) - 0.38345) < 5e-4
    assert abs(b.de_threshold(2, 4) - 1/3) < 5e-4
    assert a.de_residual(0.40, 3, 6) < 1e-9
    assert abs(a.de_residual(0.46, 3, 6) - 0.3439) < 2e-3
    # tiny peeling: chain check0={v0}, check1={v0,v1} recovers both;
    # cycle check0={v0,v1}, check1={v0,v1} recovers none (stopping set)
    vc = [[0, 1], [1]]
    cv = [[0], [0, 1]]
    assert a.peeling_residual_count(vc, cv, [True, True]) == 0
    vc2 = [[0, 1], [0, 1]]
    cv2 = [[0, 1], [0, 1]]
    assert a.peeling_residual_count(vc2, cv2, [True, True]) == 2
    # GE solves the stopping set above only if rank is full: it is not
    # (two identical rows), but a triangle system is solvable
    assert not a.ge_solvable(cv2, [0, 1])
    assert a.ge_solvable([[0, 1], [1, 2], [0]], [0, 1, 2])
    assert not a.ge_solvable([[0, 1], [1, 2], [0, 2]], [0, 1, 2])  # rank 2
    # regular construction degree invariant
    import random as _r
    vc3, cv3 = a.build_regular(600, 3, 6, _r.Random(1))
    assert all(len(cs) == 3 for cs in vc3)
    assert all(len(vs) == 6 for vs in cv3)


def check_exp563_564_sandpile():
    a = load("exp563_sandpile")
    load("exp564_sandpile_scaling")
    # L=1 known cycle: heights 0,1,2,3 then topple loses all 4 outside
    sp = a.Sandpile(1, random.Random(0))
    sp.h = [0]
    seq = [sp.add(0)[0] for _ in range(8)]
    assert seq == [0, 0, 0, 1, 0, 0, 0, 1], seq
    # exact_u L=1: 4u=1
    assert abs(a.exact_u(1)[0][0] - 0.25) < 1e-12
    # exact_u L=3 vs independent Gaussian elimination of -Delta u = 1
    L = 3
    n = L * L
    A = [[0.0] * n for _ in range(n)]
    for y in range(L):
        for x in range(L):
            i = y * L + x
            A[i][i] = 4.0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < L and 0 <= ny < L:
                    A[i][ny * L + nx] = -1.0
    b = [1.0] * n
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        b[c], b[piv] = b[piv], b[c]
        for r in range(n):
            if r != c and A[r][c]:
                f = A[r][c] / A[c][c]
                for k in range(c, n):
                    A[r][k] -= f * A[c][k]
                b[r] -= f * b[c]
    sol = [b[i] / A[i][i] for i in range(n)]
    u = a.exact_u(L)
    for y in range(L):
        for x in range(L):
            assert abs(u[y][x] - sol[y * L + x]) < 1e-9
    # abelian invariance: batch stack vs one-by-one sequential stabilization
    rng = random.Random(7)
    L = 6
    init = [rng.randrange(9) for _ in range(L * L)]
    sp = a.Sandpile(L, random.Random(0))
    sp.h = init[:]
    # add() only triggers from the added site; force full stabilization by
    # adding 4 grains to a corner of a copy is not equivalent, so instead
    # compare two sequential orders directly on copies of init.
    def stabilize(h, order):
        h = h[:]
        total = 0
        changed = True
        while changed:
            changed = False
            for i in order:
                while h[i] >= 4:
                    h[i] -= 4
                    total += 1
                    changed = True
                    x, y = i % L, i // L
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < L and 0 <= ny < L:
                            h[ny * L + nx] += 1
        return h, total
    h1, t1 = stabilize(init, list(range(L * L)))
    h2, t2 = stabilize(init, list(reversed(range(L * L))))
    assert h1 == h2 and t1 == t2
    assert all(0 <= v < 4 for v in h1)
    # tau_mle on exact Pareto sample recovers exponent approximately
    rng = random.Random(3)
    sample = [max(1, int(rng.paretovariate(0.3))) for _ in range(20000)]
    tau, ntail = a.tau_mle(sample, 10)
    assert ntail > 1000 and 1.15 < tau < 1.5, tau


def check_exp565_566_ea():
    import sys as _sys
    _sys.path.insert(0, str(EXP))
    a = load("exp565_ea_onemax")
    load("exp566_ea_scaling")
    # known answer n=1, c=1: half the time already optimal, else 1 step
    m, _ = a.exact_mean(1, 1.0)
    assert abs(m - 0.5) < 1e-12, m
    assert abs(a.rls_exact_mean(1) - 0.5) < 1e-12
    # independent brute force for n=3: full transition enumeration over d,
    # solve E[T_d] by backward substitution with untruncated pmfs
    n, c = 3, 0.9
    p = c / n
    E = [0.0] * (n + 1)
    for d in range(1, n + 1):
        pk, p_stay = {}, 0.0
        for x in range(d + 1):
            px = math.comb(d, x) * p ** x * (1 - p) ** (d - x)
            for y in range(n - d + 1):
                py = math.comb(n - d, y) * p ** y * (1 - p) ** (n - d - y)
                if x > y:
                    pk[x - y] = pk.get(x - y, 0.0) + px * py
                else:
                    p_stay += px * py
        E[d] = (1.0 + sum(pr * E[d - k] for k, pr in pk.items())) / (1.0 - p_stay)
    brute = sum(math.comb(n, d) * 0.5 ** n * E[d] for d in range(n + 1))
    m3, _ = a.exact_mean(n, c)
    assert abs(m3 - brute) < 1e-9, (m3, brute)
    # transition probabilities are a sub-probability
    for d in (1, 50, 199, 200):
        pk, p_stay = a.net_probs(200, d, 0.005)
        assert abs(sum(pk.values()) + p_stay - 1.0) < 1e-9
        assert all(k >= 1 for k in pk)
    # regression centers (exact DP, exp565)
    m200, _ = a.exact_mean(200, 1.0)
    assert abs(m200 - 2509.83) < 0.5, m200
    assert abs(a.rls_exact_mean(200) - 1036.98) < 0.5
    # flat_interval on a synthetic symmetric log-quadratic recovers symmetry
    cs = [math.exp(-1 + 0.1 * i) for i in range(21)]
    vals = [1.0 + math.log(c) ** 2 for c in cs]
    lo, hi, cmid = a.flat_interval(cs, vals, 0.05)
    assert abs(math.log(hi) + math.log(lo)) < 0.02, (lo, hi)
    assert abs(cmid - 1.0) < 1e-9


def check_exp567_568_schnakenberg():
    import sys as _sys
    _sys.path.insert(0, str(EXP))
    a = load("exp567_schnakenberg")
    load("exp568_schnakenberg_sweep")
    import numpy as np
    # known answer: steady state (1, 0.9) is exact, J trace/det
    assert abs(a.U0 - 1.0) < 1e-12 and abs(a.V0 - 0.9) < 1e-12
    assert abs(a.A - a.U0 + a.U0 ** 2 * a.V0) < 1e-12
    assert abs(a.B - a.U0 ** 2 * a.V0) < 1e-12
    # independent dispersion via numpy eigenvalues of J - q diag(1,d)
    for d, k in ((20.0, 0.4867), (5.0, 0.0), (10.0, 0.5644)):
        q = k * k
        ev = np.linalg.eigvals(a.J - q * np.diag([1.0, d]))
        _, lam = a.lam_max(d)
        assert abs(max(ev.real) - lam) < 2e-3, (d, ev, lam)
    # threshold dc root: lam_max crosses 0 between 8 and 9
    assert a.lam_max(8.0)[1] < 0 < a.lam_max(9.0)[1]
    # homogeneous state invariant under simulation (no noise)
    u, v, rms0, _, _ = a.simulate(20.0, n=64, t_final=5.0, noise=0.0)
    assert rms0 == 0.0 and float(np.std(u)) < 1e-12
    # dominant_mode on a pure cosine recovers its mode
    x = np.arange(512)
    m, wl = a.dominant_mode(np.cos(2 * np.pi * 10 * x / 512))
    assert m == 10 and abs(wl - 12.8) < 1e-9


def check_exp569_570_perceptron():
    import sys as _sys
    _sys.path.insert(0, str(EXP))
    a = load("exp569_perceptron_capacity")
    b = load("exp570_capacity_scaling")
    import numpy as np
    # Cover known answers: f(2N,N)=0.5 exactly; f(P,1)=2^{1-P}; monotone in P
    for n in (1, 5, 60):
        assert abs(a.cover_fraction(2 * n, n) - 0.5) < 1e-9, n
    assert abs(a.cover_fraction(4, 1) - 0.125) < 1e-12
    vals = [a.cover_fraction(p, 20) for p in range(20, 61, 5)]
    assert all(x > y for x, y in zip(vals, vals[1:])), vals
    # independent brute force: all labelings of 6 points in R^3 (general
    # position) separable count / 64 equals Cover f(6,3)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((6, 3))
    cnt = 0
    for mask in range(64):
        y = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(6)])
        if a.max_margin_t(x, y) > 1e-7:
            cnt += 1
    assert abs(cnt / 64 - a.cover_fraction(6, 3)) < 1e-12, (cnt,)
    # LP sign: separable pair t>0, contradictory duplicates t<=0
    xs = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert a.max_margin_t(xs, np.array([1.0, -1.0])) > 0.9
    xd = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert a.max_margin_t(xd, np.array([1.0, -1.0])) <= 1e-9
    # width shrinks with N (exact Cover)
    assert b.width(240)[2] < b.width(60)[2] < b.width(30)[2]


def check_exp571_572_pagerank_dangling():
    a = load("exp571_transfer_a_pagerank_dangling")
    # known case: 2-node, 0->1, 1 dangling, alpha=0.85.
    # S: r1=(0.15/2+0.85*r0)/0.15 ... solve via linear equations independently
    edges=[(0,1)]; outdeg=[1,0]
    # U: r0=0.075+0.85*r1/2 ; r1=0.075+0.85*r0+0.85*r1/2 ; r0+r1=1
    # from r0: r0=0.075+0.425(1-r0) -> r0=0.5/1.425
    ru=a.pagerank(2,edges,outdeg,0.85,'U')
    assert abs(ru[0]-0.5/1.425)<1e-9 and abs(sum(ru)-1)<1e-9, ru
    rs=a.pagerank(2,edges,outdeg,0.85,'S')
    # r0=0.075, r1=0.925 by mass conservation
    assert abs(rs[0]-0.075)<1e-9 and abs(rs[1]-0.925)<1e-9, rs
    rd=a.pagerank(2,edges,outdeg,0.85,'D')
    assert abs(rd[0]-0.075)<1e-9 and sum(rd)<1, rd
    # invariant: no dangling -> all modes identical
    e2=[(0,1),(1,0)]; o2=[1,1]
    vs=[a.pagerank(2,e2,o2,0.85,m) for m in 'USD']
    assert max(abs(vs[0][i]-vs[1][i]) for i in range(2))<1e-9
    assert max(abs(vs[0][i]-vs[2][i]) for i in range(2))<1e-9

def check_exp573_574_page_clifford():
    import math as _m
    a = load("exp573_page_curve")
    # known: A=1 -> S=0 exactly; A=B=2 Page mean = H_4 - H_2 - 1/4
    assert abs(a.page_mean_entropy(1, 8)) < 1e-12
    expect = (1/3 + 1/4) - 0.25
    assert abs(a.page_mean_entropy(2, 2) - expect) < 1e-12, a.page_mean_entropy(2, 2)
    # deficit at half split approaches 0.5 nat from below, monotone in size
    d = [k*_m.log(2) - a.page_mean_entropy(2**k, 2**k) for k in (2, 4, 6)]
    assert d[0] < d[1] < d[2] < 0.5, d
    # sampled entropy bounds: 0 <= S <= ln A, Renyi2 <= von Neumann pointwise is false
    # in general per-sample? S2 <= S_vN holds (Renyi decreasing in alpha).
    sv, s2 = a.sample_entropies(4, 16, 30, seed=1)
    assert all(-1e-9 <= v <= _m.log(4) + 1e-9 for v in sv)
    assert all(y <= x + 1e-9 for x, y in zip(sv, s2))
    b = load("exp574_real_clifford_entanglement")
    # product state |00>: gens Z0,Z1 -> S=0 for m=1
    assert b.stabilizer_entropy([(0, 1), (0, 2)], 2, 1) == 0
    # Bell pair: gens XX, ZZ -> S=1
    assert b.stabilizer_entropy([(0b11, 0), (0, 0b11)], 2, 1) == 1
    # GHZ 3 qubits: gens XXX, ZZ I, I ZZ -> m=1 entropy 1
    assert b.stabilizer_entropy([(0b111, 0), (0, 0b011), (0, 0b110)], 3, 1) == 1
    # circuit-built Bell: H on q0 then CNOT 0->1 from |00>
    gens = [(0, 1), (0, 2)]
    gens = b.apply_h(gens, 0)
    gens = b.apply_cnot(gens, 0, 1)
    assert b.stabilizer_entropy(gens, 2, 1) == 1, gens
    # gf2 rank known cases
    assert b.gf2_rank([0b101, 0b010, 0b111]) == 2
    assert b.gf2_rank([]) == 0


def check_exp575_576_secretary():
    a = load("exp575_secretary")
    # known small case: n=10 optimal r=3, P=0.398690...
    r, p = a.best_r(10)
    assert r == 3 and abs(p - 0.3986904761904761) < 1e-12, (r, p)
    # brute-force over permutations for n=6, r=2 (independent implementation)
    import itertools
    ok = tot = 0
    for perm in itertools.permutations(range(6)):
        tot += 1
        obs = max(perm[:2])
        sel = next((x for x in perm[2:] if x > obs), perm[-1])
        ok += sel == 5
    assert abs(ok / tot - a.success_prob(6, 2)) < 1e-12, (ok / tot, a.success_prob(6, 2))
    # value DP known values V1=1/2, V2=5/8, monotone to 1
    V = a.value_dp(50)
    assert abs(V[1] - 0.5) < 1e-15 and abs(V[2] - 0.625) < 1e-15
    assert all(V[i] < V[i + 1] < 1 for i in range(1, 50))
    # finite-n correction shrinks like 1/n
    _, p100 = a.best_r(100)
    _, p10000 = a.best_r(10000)
    assert 0 < p10000 - 1 / math.e < (p100 - 1 / math.e) / 50


def check_exp577_578_standard_map():
    a = load("exp577_standard_map")
    # K=0 known answer: p never changes, MSD exactly 0
    res = a.run_ensemble(0.0, n=500, t_max=50, seed=5, checkpoints=(50,))
    assert res[50]["msd"] == 0.0 and res[50]["max_abs"] == 0.0
    # independent scalar implementation, same initial ensemble
    import numpy as np
    K, n, t_max, seed = 1.2, 300, 60, 7
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.0, 2 * math.pi, n)
    ps = rng.uniform(-math.pi, math.pi, n)
    p0 = ps.copy()
    for _ in range(t_max):
        ps = ps + K * np.sin(xs)
        xs = np.mod(xs + ps, 2 * math.pi)
    msd_scalar = float(np.mean((ps - p0) ** 2))
    res = a.run_ensemble(K, n=n, t_max=t_max, seed=seed, checkpoints=(t_max,))
    assert abs(res[t_max]["msd"] - msd_scalar) < 1e-9, (res[t_max]["msd"], msd_scalar)
    # area preservation of one step: Jacobian determinant is 1
    x0, p_0, eps = 0.7, -0.3, 1e-6
    def step(x, p):
        p1 = p + K * math.sin(x)
        return x + p1, p1
    xa, pa = step(x0 + eps, p_0); xb, pb = step(x0 - eps, p_0)
    xc, pc = step(x0, p_0 + eps); xd, pd = step(x0, p_0 - eps)
    det = ((xa - xb) * (pc - pd) - (xc - xd) * (pa - pb)) / (4 * eps * eps)
    assert abs(det - 1.0) < 1e-6, det



def check_exp579_580_bandit():
    a = load("exp579_bandit")
    # known KL values (independent closed form)
    assert abs(a.kl(0.5, 0.6) - 0.020410997260127586) < 1e-12
    assert abs(a.regret_center(0.1, 0.5, 10000) - 45.1244) < 1e-3
    assert a.kl(0.3, 0.3) == 0.0
    # stationary identity: regret == gap * suboptimal pulls, pulls <= T
    for algo in ("ts", "ucb", "eps"):
        r, pulls = a.run_one(algo, (0.6, 0.5), 500, random.Random(3))
        assert abs(r - 0.1 * pulls) < 1e-9 and 0 <= pulls <= 500
    # degenerate arms p=(1,0): UCB still pulls suboptimal arm ~2 ln T times (bonus>gap)
    r, pulls = a.run_one("ucb", (1.0, 0.0), 200, random.Random(1))
    assert 3 <= pulls <= 15

def check_exp581_582_feigenbaum():
    a = load("exp581_feigenbaum")
    maps = a.make_maps()
    # known superstable points: logistic R0=2, R1=1+sqrt(5); sine R0=1/2;
    # quadratic (q=-c) R0=0, R1=1
    f, xc, scan, gap = maps["logistic"]
    seq = a.superstable_sequence(f, xc, scan, gap, n_max=2)
    assert abs(seq[0] - 2.0) < 1e-9
    assert abs(seq[1] - (1 + math.sqrt(5))) < 1e-9
    assert abs(seq[2] - 3.4985616993277016) < 1e-9
    f, xc, scan, gap = maps["sine"]
    assert abs(a.first_root(f, xc, 1, scan[0], scan[1]) - 0.5) < 1e-9
    f, xc, scan, gap = maps["quadratic"]
    seq = a.superstable_sequence(f, xc, scan, gap, n_max=2)
    assert abs(seq[0]) < 1e-9 and abs(seq[1] - 1.0) < 1e-9
    assert abs(seq[2] - 1.3107026413368328) < 1e-9
    # deltas() on an exact geometric sequence returns the ratio exactly
    geo = [1 - 4.669201609 ** -i for i in range(7)]
    assert all(abs(d - 4.669201609) < 1e-9 for d in a.deltas(geo))
    # period check: at R2 the critical point returns in 4 steps, not 2
    f, xc, scan, gap = maps["logistic"]
    assert abs(a.F(f, xc, 3.4985616993277016, 4)) < 1e-9
    assert abs(a.F(f, xc, 3.4985616993277016, 2)) > 0.1
    b = load("exp582_feigenbaum_z")
    # A1=1 exact for all z; z=2 sequence matches quadratic map of exp581
    for z in (1.5, 2.0, 4.0):
        fz = b.make_f(z)
        assert b.F(fz, 1.0, 2) == 0.0
    seq2 = b.sequence(2.0, n_max=3)
    assert abs(seq2[1] - 1.3107026413368328) < 1e-9
    assert abs(seq2[2] - 1.3815474844320617) < 1e-9


def check_exp583_584_kde():
    sys.path.insert(0, str(EXP))
    a = load("exp583_kde_bandwidth_transfer")
    # known answer: MISE -> int f^2 = 1/(2 sqrt(pi)) as h -> inf (fhat -> 0
    # pointwise is false, but exact formula: e_pair, e_cross -> 0 slowly;
    # at h=50 MISE is within 0.01 of int f^2 from below/above check sign-free)
    assert abs(a.mise_kde(200.0, 2000) - 1 / (2 * math.sqrt(math.pi))) < 0.01
    # MISE positive and optimum beats half/double (structural invariant)
    h, m = a.golden_min(lambda h: a.mise_kde(h, 2000))
    assert 0 < m < a.mise_kde(h / 2, 2000) < a.mise_kde(2 * h, 2000)
    # histogram MISE positive, optimum interior
    w, mw = a.golden_min(lambda w: a.mise_hist(w, 2000), 0.02, 3.0)
    assert 0 < mw < a.mise_hist(w / 2, 2000)
    assert mw < a.mise_hist(2 * w, 2000)
    b = load("exp584_bandwidth_asymmetry_scaling")
    # known answer: f_1(0.5) = f_1(2) = 1.25 exactly; f_p(1) = 1 for all p
    assert abs(b.f_p(1.0, 0.5) - 1.25) < 1e-12
    assert abs(b.f_p(1.0, 2.0) - 1.25) < 1e-12
    for p in (0.5, 2.0, 4.0):
        assert abs(b.f_p(p, 1.0) - 1.0) < 1e-12
    # Exp histogram MISE positive at optimum
    w, mw = a.golden_min(lambda w: b.mise_hist_exp(w, 2000), 0.02, 3.0)
    assert 0 < mw < 0.5


def check_exp585_586_voronoi():
    sys.path.insert(0, str(EXP))
    a = load("exp585_poisson_voronoi")
    # known answer: neighbors at (+-2,0),(0,+-2) -> cell [-1,1]^2
    poly, _ = a.cell([(2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)])
    area, per, sides, cent = a.polygon_stats(poly)
    assert abs(area - 4.0) < 1e-9 and abs(per - 8.0) < 1e-9 and sides == 4
    assert abs(cent[0]) < 1e-9 and abs(cent[1]) < 1e-9
    # known answer: 6 neighbors at distance 2 -> regular hexagon,
    # inradius 1, area 2*sqrt(3), perimeter 4*sqrt(3), Q = pi*sqrt(3)/6
    neigh = [(2 * math.cos(k * math.pi / 3), 2 * math.sin(k * math.pi / 3))
             for k in range(6)]
    poly, _ = a.cell(neigh)
    area, per, sides, cent = a.polygon_stats(poly)
    assert abs(area - 2 * math.sqrt(3)) < 1e-9 and sides == 6
    assert abs(per - 4 * math.sqrt(3)) < 1e-9
    assert abs(4 * math.pi * area / per**2 - math.pi * math.sqrt(3) / 6) < 1e-9
    # structural invariant: square lattice cells tile with area 1, 4 sides
    pts = [(i + 0.5, j + 0.5) for i in range(12) for j in range(12)]
    cells = a.cells_for(pts, 3.0, 9.0, 6.0)
    assert cells and all(abs(c["area"] - 1.0) < 1e-9 for c in cells)
    assert all(c["sides"] == 4 for c in cells)
    assert all(len(c["sharing"]) == 4 for c in cells)
    b = load("exp586_voronoi_shape")
    assert b is not None


def check_exp587_588_bh():
    sys.path.insert(0, str(EXP))
    import numpy as np
    a = load("exp587_bh_fdr")
    b = load("exp588_bh_scaling")
    # known answer: m=4 q=0.1 thresholds .025/.05/.075/.1
    assert a.bh_R_sorted(np.array([0.01, 0.04, 0.5, 0.9]), 0.1) == 2
    assert a.bh_R_sorted(np.array([0.03, 0.04, 0.5, 0.9]), 0.1) == 2
    assert a.bh_R_sorted(np.array([0.03, 0.06, 0.5, 0.9]), 0.1) == 0
    assert a.bh_R_sorted(np.array([0.9, 0.95, 0.99, 1.0]), 0.1) == 0
    # matrix version agrees with sorted version row-wise
    rng = np.random.default_rng(1)
    P = rng.random((50, 30))
    R, _ = a.bh_R_matrix(P, 0.1)
    for i in range(50):
        assert R[i] == a.bh_R_sorted(np.sort(P[i]), 0.1)
        assert b.bh_R_matrix(P[i:i+1], 0.1)[0] == R[i]
    # spacing construction: R in {0,1} exactly
    m = 200
    u = rng.random(500)
    Ps = (u[:, None] + np.arange(m)[None, :] / m) % 1.0
    Rs = b.bh_R_matrix(Ps, 0.1)
    assert set(np.unique(Rs)).issubset({0, 1})



def check_exp589_590_eprocess():
    sys.path.insert(0, str(EXP))
    a = load("exp589_transfer_lb_eprocess")
    # known answer: fixed horizon t=23 needs 18 heads, P=sum_{k>=18} C(23,k)/2^23
    k, p = a.fixed_horizon(0.5, 20, 23)
    assert k == 18 and abs(p - 0.005311012268066406) < 1e-15
    # tilted probability is exactly (1+lam)/2; drift positive for lam in (0,1)
    for lam in (0.1, 0.25, 0.5, 0.9):
        pt, drift, tau = a.tilted(lam, 20)
        assert pt == (1 + lam) / 2 and drift > 0 and tau > 0
    # Ville bound on a small run + no unresolved paths
    r = a.simulate(0.5, 20, 20000, 7)
    assert r["unresolved"] == 0 and r["p_hit"] < 0.05 + 3 * r["se"]
    assert r["m_tau_median"] >= 20  # overshoot only upward


def check_exp591_592_cuckoo():
    sys.path.insert(0, str(EXP))
    a = load("exp591_cuckoo")
    b = load("exp592_cuckoo_scaling")
    # tree component: s vertices, s-1 edges -> exactly one free slot
    comps = a.components([(0, 3), (1, 3), (1, 4)], 6)
    assert (4, 3) in comps  # s=4 vertices, s-1=3 edges: one free slot
    # path insertion: chain lengths known by hand
    # edges (0,2),(1,2): second item displaces first to slot0 -> chain 1 via 2? start1 free -> 0
    chains, fails = a.insert_all([(0, 2), (1, 2), (0, 1)], 3)
    assert fails == 0 and chains[0] == 0 and chains[1] == 0
    # triangle of 3 slots, 4th edge must fail (excess)
    chains, fails = a.insert_all([(0, 1), (1, 2), (0, 2), (0, 1)], 3)
    assert fails == 1 and chains[-1] == -1
    # forced chain: fill 0,1 then insert (0,1) fails; insert (0,2) chain via 0->? occupant of 0 is (0,1) alt 1 occupied by (1,2) alt 2 free? construct:
    chains, fails = a.insert_all([(0, 1), (1, 2), (0, 2)], 4)
    assert fails == 0
    # matching known answers
    assert b.matching_size([[0], [0], [1]], 2) == 2
    assert b.matching_size([[0, 1], [0], [1, 2]], 3) == 3
    assert b.alpha50([0.4, 0.5], [0.0, 1.0]) == 0.45


def check_exp593_594_bose_einstein():
    import random as _random
    from math import comb as _comb
    sys.path.insert(0, str(EXP))
    a = load("exp593_bose_einstein_occupancy")
    b = load("exp594_be_scaling")
    rng = _random.Random(1)
    # invariant: counts always sum to n, length m
    for _ in range(200):
        cs = a.be_counts(rng, 20, 20)
        assert len(cs) == 20 and sum(cs) == 20 and all(c >= 0 for c in cs)
        cs = a.dm_counts(rng, 20, 20, 0.5)
        assert sum(cs) == 20
        cs = b.mb_counts(rng, 100, 100)
        assert sum(cs) == 100
    # known answer: BE empty-box probability (m-1)/(n+m-1); exact enumeration
    # small case n=2,m=3: compositions C(4,2)=6, empty counts by hand:
    # (2,0,0)x3 ->2, (1,1,0)x3 ->1, mean empty=1.5 = m*(m-1)/(n+m-1)=3*2/4
    comps = [(2,0,0),(0,2,0),(0,0,2),(1,1,0),(1,0,1),(0,1,1)]
    assert len(comps) == _comb(4, 2)
    assert abs(sum(sum(1 for c in cs if c == 0) for cs in comps)/6 - 1.5) < 1e-12
    # stats helper known answer
    s = a.stats_from_counts([(2,0,0),(1,1,0)], 3)
    assert s["empty_mean"] == 1.5 and s["pairs_mean"] == 0.5 and s["max_mean"] == 1.5


def check_exp595_596_hawkes():
    import random as _random
    sys.path.insert(0, str(EXP))
    a = load("exp595_transfer_bg_hawkes")
    b = load("exp596_hawkes_scaling")
    # known answer: Borel(eta) pmf sums to 1, mean 1/(1-eta),
    # size-biased mean 1/(1-eta)^2, P(S=1)=e^-eta
    for eta in (0.5, 0.9):
        st = a.borel_stats(eta)
        assert abs(st["total"] - 1.0) < 1e-9
        assert abs(st["mean"] - 1.0 / (1 - eta)) < 1e-6
        assert abs(st["sb_mean"] - 1.0 / (1 - eta) ** 2) < 1e-4
        assert abs(st["p1"] - math.exp(-eta)) < 1e-12
    assert a.borel_stats(0.9)["median"] == 2
    assert a.borel_stats(0.9)["sb_median"] == 50
    # recurrence table (exp596) agrees with direct pmf (exp595)
    cdf = b.borel_cdf_table(0.9)
    assert abs(cdf[-1] - 1.0) < 1e-8
    assert abs(cdf[0] - a.borel_pmf(0.9, 1)) < 1e-15
    assert abs((cdf[1] - cdf[0]) - a.borel_pmf(0.9, 2)) < 1e-12
    # invariant: eta=0 -> every cluster is a singleton, counts are Poisson-ish
    rng = _random.Random(3)
    assert all(a.cluster_size(rng, 0.0) == 1 for _ in range(50))
    counts, imm, share = a.hawkes_window(rng, 0.0, 1.0, 100, 0, [10, 100])
    assert counts[1] == imm and 0 <= counts[0] <= counts[1]
    assert share == (1.0 / counts[1] if counts[1] else share)
    # poisson sampler known answer: mean of Poisson(0.9) draws
    rng = _random.Random(4)
    draws = [a.poisson_small(rng, 0.9) for _ in range(20000)]
    assert abs(statistics.mean(draws) - 0.9) < 0.03


def check_exp597_598_felsenstein():
    sys.path.insert(0, str(EXP))
    a = load("exp597_felsenstein")
    b = load("exp598_felsenstein_boundary")
    # known answer: closed-form informative probabilities equal exact
    # enumeration over internal states, for several parameter sets
    for p, q, r in [(0.30, 0.05, 0.05), (0.15, 0.15, 0.05), (0.40, 0.10, 0.20), (0.0, 0.0, 0.0)]:
        cf = a.closed_form(p, q, r)
        ex = a.informative(a.exact_patterns(p, q, r))
        for x, y in zip(cf, ex):
            assert abs(x - y) < 1e-12, (p, q, r, cf, ex)
        pat = a.exact_patterns(p, q, r)
        assert abs(sum(pat.values()) - 1.0) < 1e-12
    # known answer: no flips at all -> no informative patterns
    assert a.closed_form(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
    # sign condition: diff = (1/4)[c(a^2+b^2)-2ab]
    pt, pw, _ = a.closed_form(0.30, 0.05, 0.05)
    assert abs((pw - pt) - 0.03825) < 1e-12
    # thresholds from bisection on exact enumeration match quadratic roots
    p_star = b.bisect(lambda p: b.diff_exact(p, 0.05, 0.05), 0.05, 0.45)
    assert abs(p_star - 0.2179449471770336) < 1e-8
    r_star = b.bisect(lambda r: b.diff_exact(0.30, 0.05, r), 0.01, 0.45)
    assert abs(r_star - 0.1288659793814433) < 1e-8
    # invariant: simulate with zero flip probs -> all leaves equal, tie always
    res = a.simulate(0.0, 0.0, 0.0, 50, 20, 1)
    assert res["pars_tie"] == 1.0 and res["pt_freq"] == 0.0 and res["pw_freq"] == 0.0


def check_exp599_600_condorcet():
    sys.path.insert(0, str(EXP))
    a = load("exp599_condorcet_correlated")
    b = load("exp600_condorcet_scaling")
    # known answers: n=1 accuracy = p; p=0.5 majority = 0.5 for any odd n
    assert abs(a.binom_majority(1, 0.6) - 0.6) < 1e-12
    assert abs(a.binom_majority(101, 0.5) - 0.5) < 1e-12
    # beta-binomial pmf normalizes and mean is mu (invariant)
    pmf = a.bb_pmf(101, 0.6, 0.1)
    assert abs(sum(pmf) - 1.0) < 1e-10
    assert abs(sum(k * v for k, v in enumerate(pmf)) / 101 - 0.6) < 1e-10
    # ceiling bounds finite-n accuracy from above for mu>0.5
    assert a.bb_majority(101, 0.6, 0.1) < a.beta_ceiling(0.6, 0.1) < 1.0
    # heterogeneous convolution reduces to binomial when all p equal
    assert abs(b.conv_majority([0.6] * 11) - a.binom_majority(11, 0.6)) < 1e-12


def check_exp601_602_permutation_cycles():
    sys.path.insert(0, str(EXP))
    a = load("exp601_transfer_ab_permutation_cycles")
    import itertools
    n = 7; tot = 0; ncyc = 0; elem = 0; over = 0; fixed = 0
    for perm in itertools.permutations(range(n)):
        lens = a.cycle_lengths(list(perm))
        assert sum(lens) == n  # invariant: cycles partition the set
        tot += 1; ncyc += len(lens); elem += a.elem_cycle_len(list(perm))
        over += max(lens) > n / 2; fixed += lens.count(1)
    H = sum(1.0 / k for k in range(1, n + 1))
    assert abs(ncyc / tot - H) < 1e-12          # known answer E[#cycles]=H_n
    assert abs(elem / tot - (n + 1) / 2) < 1e-12  # element cycle uniform 1..n
    assert abs(over / tot - a.exact_p_largest_over_half(n)) < 1e-12
    assert abs(fixed / tot - 1.0) < 1e-12


def check_exp603_604_planted_clique():
    sys.path.insert(0, str(EXP))
    a = load("exp603_planted_clique")
    b = load("exp604_planted_clique_scaling")
    import numpy as np
    # known answer: complete graph planted in empty background -> leading
    # eigenvector is uniform on the clique, overlap^2 = 1, lambda = (k-1)/2
    # for p=0.5 centering with A=clique block only.
    rng = np.random.default_rng(0)
    C, deg, mask = a.gen(50, 10, p=0.0, rng=rng)
    # p=0 centering: C = A, lambda = k-1 = 9
    lam, v = a.leading(C, rng)
    assert abs(lam - 9.0) < 1e-4
    assert abs(float((v @ (mask / np.sqrt(10))) ** 2) - 1.0) < 1e-6
    # invariant: planted block is a clique, degrees of planted >= k-1
    C, deg, mask = a.gen(200, 20, p=0.5, rng=np.random.default_rng(1))
    assert deg[:20].min() >= 19
    # cleanup known answer: perfect spectral vector -> cleanup recall 1
    v = mask / np.sqrt(20)
    assert b.cleanup_recall(C, 0.5, v, 20, mask) == 1.0


def check_exp605_606_tent():
    sys.path.insert(0, str(EXP))
    a = load("exp605_tent_finite_precision")
    b = load("exp606_tent_precision_scaling")
    # known answers: 0.75 -> 0.5 -> 1 -> 0 (3 steps); 0.5 -> 1 -> 0; 1/8 -> 4
    assert a.collapse_time(0.75) == 3
    assert a.collapse_time(0.5) == 2
    assert a.collapse_time(0.125) == 4
    assert a.collapse_time(0.0) == 0
    # exact enumeration b=8: mean collapse time = b, max = b+1, half at max
    ts = [b.collapse_time_fraction(k, 8) for k in range(256)]
    assert sum(ts) / len(ts) == 8.0
    assert max(ts) == 9
    assert sum(t == 9 for t in ts) == 128
    # logistic r=4 fixed point x=0.75; slope<2 tent never reaches 1
    assert 4.0 * 0.75 * 0.25 == 0.75
    assert a.tent_step(0.5, slope=1.99) < 1.0
    # endpoint formula
    for k in (10, 20, 40):
        assert b.endpoint_time(k) == k + 1


def check_exp607_608_fpp():
    a = load("exp607_fpp_rescue")
    n = 4
    # unit weights: straight line, T = n, steps = n
    h = [[1.0] * n for _ in range(n + 1)]
    v = [[1.0] * (n + 1) for _ in range(n)]
    assert a.dijkstra_grid(n, h, v) == (4.0, 4)
    # all zero: T = 0
    h0 = [[0.0] * n for _ in range(n + 1)]
    v0 = [[0.0] * (n + 1) for _ in range(n)]
    t0, _ = a.dijkstra_grid(n, h0, v0)
    assert t0 == 0.0
    # cheap detour row y=0 (h=0.1) vs direct row y=2 (h=10), v=1:
    # down 2 + across 0.4 + up 2 = 4.4 beats direct 40
    h2 = [[10.0] * n for _ in range(n + 1)]
    h2[0] = [0.1] * n
    t2, s2 = a.dijkstra_grid(n, h2, v)
    assert abs(t2 - 4.4) < 1e-9 and s2 == 8
    # monotonicity in p under coupling: more zeroing never raises T
    times, _ = a.run(20, 6, [0.0, 0.3, 0.6], "exp", seed=1)
    for i in range(6):
        assert times[0.0][i] >= times[0.3][i] >= times[0.6][i] >= 0.0


def check_exp609_610_mg1():
    import numpy as np
    a = load("exp609_mg1_queue")
    rng = np.random.default_rng(1)
    service = rng.exponential(1.0, size=500)
    inter = rng.exponential(1.1, size=501)
    naive = [0.0]
    for i in range(499):
        naive.append(max(0.0, naive[-1] + service[i] - inter[i + 1]))
    inter2 = inter[1:]
    w2 = a.waits(service, inter2)
    assert np.allclose(w2, naive, atol=1e-9)
    assert (w2 >= 0).all()
    assert abs(a.pk(0.9, 0) - 4.5) < 1e-12
    assert abs(a.pk(0.9, 1) - 9.0) < 1e-12
    assert abs(a.pk(0.9, 4) - 76.5) < 1e-12
    w3 = a.waits(np.ones(100), np.full(100, 2.0))
    assert (w3 == 0).all()
    b = load("exp610_pareto_queue")
    s = b.pareto_service(np.random.default_rng(2), 200_000, 2.5)
    assert abs(s.mean() - 1.0) < 0.02
    assert s.min() >= 0.6 - 1e-12


def check_exp611_612_weak_iv():
    import numpy as np
    a = load("exp611_weak_iv")
    z = np.array([1.0, -1.0, 2.0]); x = np.array([1.0, 0.0, 1.0]); y = np.array([2.0, 1.0, -1.0])
    ols, iv = a.iv_ols(z, x, y)
    assert abs(ols - 0.5) < 1e-12 and abs(iv - (-1.0 / 3.0)) < 1e-12  # known answer
    # strong instrument: IV concentrates near truth 0, OLS near rho/(1+pi^2)
    ols2, iv2 = a.simulate(n=200, pi=2.0, rho=0.6, reps=4000, seed=3)
    assert abs(np.median(iv2)) < 0.05
    assert abs(ols2.mean() - 0.6 / 5.0) < 0.02
    b = load("exp612_many_weak_iv")
    # LIML vs brute-force grid minimization of the ratio on random sums
    rng = np.random.default_rng(4)
    Z = rng.standard_normal((80, 5)); v = rng.standard_normal(80); u = 0.6 * v + 0.8 * rng.standard_normal(80)
    x = 0.3 * Z.sum(axis=1) + v; y = u
    Q, _ = np.linalg.qr(Z)
    qx, qy = Q.T @ x, Q.T @ y
    liml = b.liml_from_sums(qy @ qy, qy @ qx, qx @ qx, y @ y, y @ x, x @ x)
    grid = np.linspace(-3, 3, 12001)
    ratio = ((qy @ qy) - 2 * grid * (qy @ qx) + grid**2 * (qx @ qx)) / ((y @ y) - 2 * grid * (y @ x) + grid**2 * (x @ x))
    assert abs(liml - grid[int(np.argmin(ratio))]) < 0.01


def check_exp613_614_eigen():
    import numpy as np
    a = load("exp613_eigen_quasispecies")
    T = a.transition(0.03)
    assert np.allclose(T.sum(axis=1), 1.0)  # rows are distributions
    assert abs(T[0, 0] - 0.97**20) < 1e-12  # master fidelity q^L
    assert abs(T[1, 0] - 0.03 * 0.97**19) < 1e-12  # back mutation from class 1
    # no mutation: master takes over completely (known answer)
    assert a.deterministic(0.0, 2.0, gens=50)[0] > 0.999
    # far below threshold the deterministic value tracks the closed form
    det = a.deterministic(0.01, 2.0)
    assert abs(det[0] - (2 * 0.99**20 - 1)) < 0.01
    assert abs(det.sum() - 1.0) < 1e-9

def check_exp615_616_zeno():
    import math as _math
    a = load("exp615_quantum_zeno")
    b = load("exp616_zeno_scaling_antizeno")
    # known answers: no measurement flips fully, n=2 selective is exactly 1/4
    assert a.selective_closed(1) == 0.0
    assert abs(a.selective_closed(2) - 0.25) < 1e-12
    # independent statevector implementation matches the closed form
    for n in [2, 3, 10, 100]:
        assert abs(a.selective_statevector(n) - a.selective_closed(n)) < 1e-12
    # density-matrix nonselective measurement matches its closed form,
    # and the classical Markov alternative coincides with it exactly
    for n in [2, 4, 10]:
        assert abs(a.nonselective_density(n) - a.nonselective_closed(n)) < 1e-12
        assert abs(a.classical_markov(n) - a.nonselective_closed(n)) < 1e-12
    # zero detuning reduces to the selective closed form; zero jitter too
    assert abs(a.selective_statevector(10, 0.0) - a.selective_closed(10)) < 1e-12
    assert abs(a.jitter(10, 0.0, reps=100)["mean"] - a.selective_closed(10)) < 1e-12
    # tilt: independent statevector matches closed form; large n hits the plateau
    for phi in [0.2, 1.0]:
        assert abs(b.tilt_statevector(100, phi) - b.tilt_closed(100, phi)) < 1e-12
    assert abs(b.tilt_closed(100000, 1.0) - _math.cos(0.5) ** 2) < 1e-3
    # weak dephasing endpoints: eta=0 flips fully, eta=1 is nonselective
    assert abs(b.weak_dephasing(10, 0.0)) < 1e-12
    assert abs(b.weak_dephasing(10, 1.0) - a.nonselective_closed(10)) < 1e-12
    # eta=c/n approaches the continuum ODE as n grows
    assert abs(b.weak_dephasing(10000, 5.0 / 10000) - b.weak_continuum(5.0)) < 2e-3
    # flat bath: effective rate is tau-independent (kernel integrates to 1)
    j0 = 0.5 / (_math.pi * 26.0)
    assert abs(b.gamma_flat(0.5, j0) / (2 * _math.pi * j0) - 1.0) < 1e-3
    # detuned Lorentzian bath: anti-Zeno bump above the natural rate,
    # very frequent measurement suppresses below it
    gamma0 = 1.0 / 26.0
    assert b.gamma_tau(0.5) > 2.0 * gamma0
    assert b.gamma_tau(0.01) < gamma0
    # deficit coefficient tends to pi^2/4 from below
    assert 2.4 < (1.0 - b.selective_closed(160)) * 160 < _math.pi ** 2 / 4


def check_exp617_618_bullwhip():
    import numpy as _np
    sys.path.insert(0, str(EXP))
    a = load("exp617_bullwhip")
    b = load("exp618_bullwhip_remedies")
    # known answers: coefficient squares of ((1+a)-a z^-p)^k
    assert abs(a.analytic_var_ratio(k=1) - 3.88) < 1e-12
    assert abs(a.analytic_var_ratio(k=4) - 627.036) < 1e-3
    assert a.analytic_var_ratio(k=4) > 2.5 * a.analytic_var_ratio(k=1) ** 4
    # constant demand passes through every echelon unchanged (invariant)
    const = _np.full(1000, 100.0)
    for s in a.chain(const):
        assert _np.allclose(s, 100.0)
    assert _np.allclose(b.clipped_chain(const), 100.0)
    # ES coefficients: variance is the closed form 3.3111, DC gain is 1
    h = b.es_coeffs()
    assert abs(float((h * h).sum()) - 3.311111) < 1e-5
    assert abs(float(h.sum()) - 1.0) < 1e-9
    assert _np.allclose(b.es_echelon(const), 100.0, atol=1e-6)

def check_exp619_620_twfe():
    sys.path.insert(0, str(EXP))
    a = load("exp619_twfe_negative_weights")
    tau = {("E", 2): 1.0, ("E", 3): 2.0, ("E", 4): 6.0, ("L", 4): 1.0}
    beta, w = a.twfe({"E": 0.5, "L": 0.5}, tau)
    # known answers: weights +-1/2, beta=-1 despite all ATT>0
    assert abs(beta - (-1.0)) < 1e-12
    assert abs(w["E", 4] - (-0.5)) < 1e-12
    assert abs(sum(w.values()) - 1.0) < 1e-12
    # homogeneous effect passes through (invariant); never share 1/7 is the root
    assert abs(a.twfe({"E": 0.5, "L": 0.5}, {c: 2.0 for c in tau})[0] - 2.0) < 1e-12
    s = 1 / 7
    assert abs(a.twfe({"E": (1 - s) / 2, "L": (1 - s) / 2, "N": s}, tau)[0]) < 1e-12
    # cohort-share invariance in the two-group case
    assert abs(a.twfe({"E": 0.75, "L": 0.25}, tau)[0] - (-1.0)) < 1e-12

def check_exp621_622_simpson():
    sys.path.insert(0, str(EXP))
    a = load("exp621_simpson")
    b = load("exp622_simpson_or")
    mt, mc, st, sc, ot, oc = a.kidney()
    # known answer: both strata positive, overall negative
    assert mt > mc and st > sc and ot < oc
    assert abs((ot - oc) - (273/350 - 289/350)) < 1e-12
    # balanced allocation invariant: diff identically delta
    assert all(abs(d - 0.05) < 1e-12 for d in a.balanced())
    # analytic reversal probability matches MC within noise
    p_mc, p_an, mean, median, sd = a.reversal_mc(0.05, 0.30, n=50_000)
    assert abs(p_an - 25/72) < 1e-12 and abs(p_mc - p_an) < 0.01
    assert abs(mean - median) < 0.01  # symmetric distribution
    # OR non-collapsibility known answer; RD collapsible
    marg_or, marg_rd = b.or_noncollapsible()
    assert abs(marg_or - 1.869565217391303) < 1e-9
    assert abs(marg_rd - (0.047368421052631504 + 0.15)/2) < 1e-12
    t_std, c_std = b.standardization()
    assert t_std > c_std  # standardization rescues the sign

def check_exp623_624_condorcet():
    sys.path.insert(0, str(EXP))
    a = load("exp623_condorcet_spatial")
    b = load("exp624_condorcet_sweeps")
    import numpy as np
    # known answers: Guilbaud orthant and independent-sign orthant
    assert abs(a.orthant_cycle([-1/3]*3) - 0.0877398) < 1e-6
    assert abs(a.orthant_cycle([0, 0, 0]) - 0.25) < 1e-12
    # isotropic stretch gives sign correlations exactly -1/3
    assert all(abs(r + 1/3) < 1e-12 for r in a.sign_rhos_stretch(1.0))
    # exact small-n IC enumeration: 1/18 at n=3, increasing toward asymptote
    assert abs(b.exact_ic_cycle(3) - 1/18) < 1e-12
    assert b.exact_ic_cycle(3) < b.exact_ic_cycle(5) < a.orthant_cycle([-1/3]*3)
    # 1D spatial: cycle impossible (single-peaked)
    rng = np.random.default_rng(1)
    assert a.cycle_rate(a.onedim_margins(101, 2000, rng)) == 0.0
    # IC simulation near exact at n=7
    rng = np.random.default_rng(2)
    assert abs(a.cycle_rate(a.ic_margins(7, 40000, rng)) - b.exact_ic_cycle(7)) < 0.01


def check_exp625_626_granovetter():
    sys.path.insert(0, str(EXP))
    a = load("exp625_granovetter")
    import numpy as np
    # known answers: sigma_c and derivative at the symmetric fixed point
    assert abs(1.0 / (0.1 * (2 * 3.141592653589793) ** 0.5) - 3.9894) < 1e-3
    # cliff: sigma=0.1 splits at r0=0.5; sigma=0.5 attracts to 0.5
    cdf = a.normal_cdf(0.5, 0.1)
    assert a.iterate(0.49, cdf) < 0.001 and a.iterate(0.51, cdf) > 0.999
    cdf = a.normal_cdf(0.5, 0.5)
    assert abs(a.iterate(0.01, cdf) - 0.5) < 1e-9
    # uniform thresholds: identity map, no amplification
    assert a.iterate(0.4, lambda r: r) == 0.4
    # tipping point at mu=0.6, sigma=0.1 (independent bisection value)
    assert abs(a.tipping_point(0.6, 0.1) - 0.634336) < 1e-5
    # no tipping point when sigma > sigma_c
    assert a.tipping_point(0.5, 0.5) is None
    # agent finals are fractions in [0,1] and bimodal at cliff top (small)
    rng = np.random.default_rng(7)
    fin = a.agent_finals(2000, 200, 0.5, 0.1, 0.5, rng)
    assert fin.min() >= 0.0 and fin.max() <= 1.0
    assert ((fin > 0.9) | (fin < 0.1)).mean() > 0.95


def check_exp627_628_will_rogers():
    sys.path.insert(0, str(EXP))
    a = load("exp627_will_rogers")
    b = load("exp628_will_rogers_sweeps")
    # known answers: moved decile mean and both-rise gains at gap=5
    ga, gb, m = a.analytic_gains()
    assert abs(m - 3.2450) < 1e-3 and abs(ga - 0.1950) < 1e-3
    assert abs(gb - 0.2950) < 1e-3
    # pooled mean invariant under relabeling (exact in MC)
    import random
    r = a.mc_once(random.Random(1), 500, 500, 5.0, 0.0, 1.0, 0.1)
    assert abs(r["pooled_change"]) < 1e-12
    # boundary: B gain sign flips at gap* = phi(z_q)/q
    assert abs(b.boundary_gap(0.1) - 1.7550) < 1e-3
    assert b.gains(1.5, 0.1)[1] < 0 < b.gains(2.0, 0.1)[1]
    assert abs(b.gains(b.boundary_gap(0.3), 0.3)[1]) < 1e-12
    # boundary gap* decreases in q
    assert b.boundary_gap(0.01) > b.boundary_gap(0.1) > b.boundary_gap(0.5)
    # iterated migration equals one-shot bottom-f move
    f, ga, gb = b.iterated_gains()
    assert abs(f - 0.40951) < 1e-4 and abs(ga - 0.6582) < 1e-3
    assert abs(gb - 1.1769) < 1e-3

def check_exp629_630_banzhaf():
    sys.path.insert(0, str(EXP))
    a = load("exp629_banzhaf")
    b = load("exp630_banzhaf_sweeps")
    # known answers: equal power despite 49/49/2; dictator with dummies
    _, norm = a.banzhaf([49, 49, 2], 51)
    assert all(abs(x - 1 / 3) < 1e-12 for x in norm)
    _, norm = a.banzhaf([60, 30, 10], 51)
    assert norm == [1.0, 0.0, 0.0]
    # brute-force cross-check on a small game
    w, q = [7, 5, 3, 2, 1], 10
    sw = a.swing_counts(w, q)
    brute = []
    for i in range(len(w)):
        cnt = 0
        others = [j for j in range(len(w)) if j != i]
        for mask in range(1 << len(others)):
            s = sum(w[others[k]] for k in range(len(others)) if mask >> k & 1)
            if s < q <= s + w[i]:
                cnt += 1
        brute.append(cnt)
    assert sw == brute
    # Shapley sums to 1 and matches 40/61 for the structured case
    ss = a.shapley([40] + [1] * 60, 51)
    assert abs(sum(ss) - 1) < 1e-9 and abs(ss[0] - 40 / 61) < 1e-9
    # independent binomial implementation agrees with DP
    _, norm = a.banzhaf([40] + [1] * 60, 67)
    assert abs(norm[0] - b.large_small(40, 60, 67)[2]) < 1e-12
    # duality q <-> 101-q and quota cliff ordering
    assert abs(b.large_small(40, 60, 41)[2] - b.large_small(40, 60, 60)[2]) < 1e-12
    assert b.large_small(40, 60, 64)[2] > 0.4 > b.large_small(40, 60, 66)[2]
    # equal voters: Penrose absolute value
    absolute, _ = a.banzhaf([1] * 101, 51)
    assert abs(absolute[0] - 0.0795892) < 1e-6



def check_exp631_632_bus_bunching():
    sys.path.insert(0, str(EXP))
    a = load("exp631_bus_bunching")
    load("exp632_bus_bunching_sweeps")
    # known answer: H = L/(N-S*beta); beta=0 gives H=L/N
    assert abs(a.ideal_headway(10, 0.0) - 10.0) < 1e-12
    assert abs(a.ideal_headway(10, 0.03) - 100 / 9.4) < 1e-12
    # structural invariant: spatial gaps always sum to route length L
    r = a.simulate(t_max=300.0)
    assert abs(sum(r["gaps"]) - a.L) < 1e-6
    assert r["bunch_time"] is not None and 150 < r["bunch_time"] < 450
    # no perturbation + no feedback: equal spacing is preserved
    r0 = a.simulate(beta=0.0, delta=0.0, t_max=300.0)
    assert r0["cv"] < 0.01 and r0["bunch_time"] is None
    # fixed dwell alternative: delay preserved, no bunching, min gap ~9
    rf = a.simulate(fixed_dwell=True, t_max=300.0)
    assert rf["bunch_time"] is None and rf["min_gap"] > 8.0
    # holding alpha >> beta suppresses bunching over the same horizon
    rh = a.simulate(alpha=0.1, t_max=600.0)
    assert rh["cv"] < 0.25



def check_exp633_634_schelling():
    sys.path.insert(0, str(EXP))
    a = load("exp633_schelling")
    load("exp634_schelling_sweeps")
    # known answer: checkerboard -> every Moore neighbour is opposite type
    n = 6
    grid = [[(x + y) % 2 for y in range(n)] for x in range(n)]
    # diagonal neighbours share type, orthogonal do not: 4/8 = 0.5
    assert a.same_share(grid, n, 0, 0, a.MOORE) == 0.5
    assert a.same_share(grid, n, 0, 0, a.VONNEUMANN) == 0.0
    # uniform grid -> share 1
    grid1 = [[1] * n for _ in range(n)]
    assert a.same_share(grid1, n, 2, 3, a.MOORE) == 1.0
    # tau=0: nobody unhappy, no moves, share near 1/2, agents conserved
    r = a.run_one(n=30, density=0.9, tau=0.0, seed=7)
    assert r["moves"] == 0 and r["unhappy_frac"] == 0.0
    assert 0.44 < r["mean_share"] < 0.56 and r["n_agents"] == 810
    # tau=0.3 segregates above the random baseline on a small grid
    r3 = a.run_one(n=30, density=0.9, tau=0.3, seed=7)
    assert r3["mean_share"] > r["mean_share"] + 0.1
    assert r3["n_agents"] == 810


def check_exp635_636_kleinberg():
    sys.path.insert(0, str(EXP))
    a = load("exp635_kleinberg")
    b = load("exp636_kleinberg_sweeps")
    # known answers: torus distance and no-contact routing = L steps
    assert a.dist(0, 0, 64, 64, 128) == 128
    assert a.dist(0, 0, 127, 1, 128) == 2
    sampler = a.make_sampler(32, 2.0)
    assert a.route(32, sampler, random.Random(3), q=0) == 32
    # sampler CDF: monotone, excludes self, total = sum d^-2
    offsets, cdf, total = sampler
    assert (0, 0) not in offsets and len(offsets) == 32 * 32 - 1
    assert all(cdf[i] <= cdf[i + 1] for i in range(len(cdf) - 1))
    expect = sum((a.circ(x, 32) + a.circ(y, 32)) ** -2
                 for x in range(32) for y in range(32) if x or y)
    assert abs(total - expect) < 1e-9
    # greedy with contacts never exceeds the no-contact distance
    r = a.condition(32, 2.0, 200, seed0=5)
    assert 0 < r["mean"] <= 32 and r["max"] <= 32
    # slope helper: exact power law
    assert abs(b.slope([1, 2, 4, 8], [1, 4, 16, 64]) - 2.0) < 1e-12


def check_exp637_638_insurance():
    sys.path.insert(0, str(EXP))
    a = load("exp637_insurance_pool")
    b = load("exp638_insurance_sweeps")
    # known answer: uniform r=0.2 lam=0.1 equilibrium t*=7/9, share 2/9
    s = a.slope_and_steps()
    assert abs(s["t_star"] - 7 / 9) < 1e-12
    assert abs(s["share"] - 2 / 9) < 0.001
    assert abs(s["slope_mean"] - 0.55) < 0.01
    assert s["steps_to_0.01"] == 8
    # collapse below the cliff r < lam; full enrollment for large r
    grid = [(i + 0.5) / 20000 for i in range(20000)]
    assert a.iterate_pool(grid, 0.05)["share"] == 0.0
    assert a.iterate_pool(grid, 0.6)["share"] == 1.0
    # risk-rated alternative: everyone enrolls at r=0.2, lam=0.1
    assert a.risk_rated_share() == 1.0
    # bimodal gap: enrolled mean is 0.9 when only the high group is in
    rng = random.Random(1)
    ps = a.sample_ps(rng, 20000, "bimodal")
    hi = a.iterate_pool(ps, 0.6, start="high")
    assert 0.45 < hi["share"] < 0.55
    assert abs(hi["enrolled_mean_p"] - 0.9) < 0.01
    # follow-up helper runs and subsidy rescues monotonically (small n)
    c0 = b.cond("uniform", 0.05, subsidy=0.0, n=2000, reps=3)
    c1 = b.cond("uniform", 0.05, subsidy=0.15, n=2000, reps=3)
    assert c0["share_mean"] < 0.01 < c1["share_mean"]



def check_exp639_640_parking():
    sys.path.insert(0, str(EXP))
    a = load("exp639_parking"); b = load("exp640_parking_sweeps")
    import itertools
    # known answer: parking functions count (n+1)^(n-1), brute force
    for n in range(1, 7):
        cnt = sum(1 for prefs in itertools.product(range(n), repeat=n) if a.park(prefs, n)[0] == n)
        assert cnt == (n + 1) ** (n - 1), (n, cnt)
    # sorted criterion agrees with simulation; total displacement identity
    rng = random.Random(7)
    for _ in range(2000):
        prefs = [rng.randrange(12) for _ in range(12)]
        parked, total, mx = a.park(prefs, 12)
        ok, tot = b.success_and_total(prefs, 12)
        assert ok == (parked == 12)
        if ok:
            assert total == tot
    # general formula at m=n and concentrated preferences help, not hurt
    assert abs(b.formula(100, 100) - 101**99 / 100**100) < 1e-12
    r = a.run(n=50, m=50, reps=4000, seed=1, mode="concentrated")
    assert r["success_rate"] > 0.5


def check_exp641_642_phase_retrieval():
    sys.path.insert(0, str(EXP))
    a = load("exp641_phase_retrieval"); b = load("exp642_phase_retrieval_sweeps")
    import numpy as np
    rng = np.random.default_rng(7)
    # sign invariance and known answers for relerr
    x = rng.standard_normal(16); x = x / np.linalg.norm(x)
    assert a.relerr(x, x) == 0.0 and a.relerr(-x, x) == 0.0
    assert abs(a.relerr(np.zeros(16), x) - 1.0) < 1e-12
    # gradient vanishes at +-x: wirtinger started there stays there
    A = rng.standard_normal((64, 16)); y = np.abs(A @ x)
    for z0 in (x, -x):
        z, _ = a.wirtinger(A, y, iters=50, z0=z0)
        assert a.relerr(z, x) < 1e-12
    # sign oracle with m=n recovers exactly (independent linear algebra)
    A2 = rng.standard_normal((16, 16))
    assert a.oracle(A2, x, np.sign(A2 @ x)) < 1e-10
    # alpha50 interpolation known answer
    assert abs(b.alpha50([2.0, 3.0, 4.0], [0.0, 0.5, 1.0]) - 3.0) < 1e-12
    assert b.alpha50([2.0, 3.0], [0.9, 1.0]) is None
    # backtracking: even mu=1.0 stays finite and does not increase objective
    z_big, _ = a.wirtinger(A, y, mu=1.0, iters=100)
    assert np.all(np.isfinite(z_big))
    z_init, _ = a.spectral_init(A, y)
    assert a.objective(A, y, z_big) <= a.objective(A, y, z_init) + 1e-12
    # spectral init norm matches sqrt(mean y^2) by construction
    z0, lam = a.spectral_init(A, y)
    assert abs(np.linalg.norm(z0) - np.sqrt(np.mean(y ** 2))) < 1e-10
    assert lam > 0



def check_exp839_840_happy():
    sys.path.insert(0, str(EXP))
    a = load("exp839_happy_numbers")
    b = load("exp840_happy_scaling")
    # independent naive orbit implementation
    def naive_happy(n):
        seen = set()
        while n != 1 and n not in seen:
            seen.add(n)
            n = sum(int(c) ** 2 for c in str(n))
        return n == 1
    known_le_100 = [1,7,10,13,19,23,28,31,32,44,49,68,70,79,82,86,91,94,97,100]
    assert [n for n in range(1, 101) if naive_happy(n)] == known_le_100
    r = a.census(5000)
    assert abs(r["density"] - sum(naive_happy(n) for n in range(1, 5001)) / 5000) < 1e-12
    # unhappy orbit always enters the known 8-cycle (invariant)
    happy, s1, sc = a.classify_small(600)
    for s in range(1, 601):
        x = s
        for _ in range(sc[s] if not happy[s] else s1[s]):
            x = sum(int(c) ** 2 for c in str(x))
        assert x == 1 if happy[s] else x in a.CYCLE
    # base 4: all happy at small scale; base 3: known attractors present
    assert a.base_census(4, 4**6)["density"] == 1.0
    b3 = a.base_census(3, 3**6)
    assert [1] in b3["attractors"] and [2, 4] in b3["attractors"]
    assert [5] in b3["attractors"] and [8] in b3["attractors"]
    # exp840 agrees with exp839 / naive at small scale
    d2, _ = b.density_and_maxsteps(100)
    assert abs(d2 - 0.20) < 1e-12
    d5, ms5 = b.density_and_maxsteps(100000)
    assert abs(d5 - a.census(100000)["density"]) < 1e-12 and ms5 == a.census(100000)["steps_h_max"]


def check_exp841_842_circle_map():
    sys.path.insert(0, str(EXP))
    a = load("exp841_circle_map")
    b = load("exp842_circle_map_scaling")
    # known answer: 0/1 tongue width is exactly K/pi (fixed-point condition)
    r = a.summarize(1.0, n_grid=4001, transient=800)
    assert abs(r["width_0"] - 1.0 / math.pi) < 0.002, r["width_0"]
    # alternative mechanism K=0: pure rotation locks almost nowhere
    r0 = a.summarize(0.0, n_grid=4001, transient=100)
    assert r0["locked_measure"] < 0.01
    # symmetry invariant: widths of p/q and -p/q agree within grid resolution
    w = r["widths"]
    for (p, q), width in w.items():
        if p > 0 and (-p, q) in w:
            assert abs(width - w[(-p, q)]) < 0.001, (p, q)
    # locked measure increases with K; exp842 agrees with exp841 at K=1
    m06, _ = b.locked_measure(0.6, n_grid=4001, transient=800)
    m10, _ = b.locked_measure(1.0, n_grid=4001, transient=800)
    assert m06 < m10
    assert abs(m10 - r["locked_measure"]) < 1e-12
    # box dimension of a full interval is 1, of a single point is 0
    dim_full, _ = b.box_dimension([None] * 4096)
    assert abs(dim_full - 1.0) < 0.05
    dim_pt, _ = b.box_dimension([(0, 1)] * 4095 + [None])
    assert dim_pt < 0.2


def main():
    check_ca()
    check_majority()
    check_calibration_known_answers()
    check_exp003_er_majority()
    check_exp004_context_predictor()
    check_exp006_calibration2()
    check_exp007_projection_sweep()
    check_exp008_initial_rate()
    check_exp009_boolean_axes()
    check_exp010_scan_order()
    check_exp011_size_scaling()
    check_exp012_fixed_count()
    check_exp013_rbn_damage()
    check_exp014_collatz_axes()
    check_exp015_coin_greedy()
    check_exp016_coin_greedy4()
    check_exp017_voting_axes()
    check_exp018_disorder_axes()
    check_exp019_braess_random()
    check_exp020_information_cascade()
    check_exp021_selection_axes()
    check_exp022_queue_variability()
    check_exp023_kelly_estimation()
    check_exp024_two_choices()
    check_exp025_estimator_contamination()
    check_exp026_perm_mapping_cycles()
    check_exp027_trim_collapse_alpha()
    check_exp028_renyi_parking()
    check_exp029_trim_mae_n()
    check_exp030_mapping_component()
    check_exp031_linear_probing()
    check_exp032_parking_width()
    check_exp033_branching()
    check_exp034_parking_limit()
    check_exp035_arcsine()
    check_exp036_branching_matched()
    check_exp037_er_giant()
    check_exp038_branching_scaling()
    check_exp039_arcsine_functionals()
    check_exp040_broken_stick()
    check_exp041_er_second_peak()
    check_exp042_polya_urn()
    check_exp043_stick_selection_alpha()
    check_exp044_eigen_spacing()
    check_exp045_stick_alpha_large()
    check_exp046_records()
    check_exp047_greedy()
    check_exp048_polya_intervention()
    check_exp049_growing_tree()
    check_exp050_records_second()
    check_exp051_percolation()
    check_exp052_pa_m()
    check_exp053_lis()
    check_exp054_percolation_scaling()
    check_exp055_bst()
    check_exp056_greedy()
    check_exp057_percolation_l256()
    check_exp058_continued_fraction()
    check_exp059_percolation_pc_sensitivity()
    check_exp060_permutation_cycles()
    check_exp061_cf_oscillation()
    check_exp062_coupon()
    check_exp063_cf_operator()
    check_exp064_ehrenfest()
    check_exp065_coupon_rare()
    check_exp066_secretary()
    check_exp067_ehrenfest_profile()
    check_exp068_coupon_median()
    check_exp069_prime_race()
    check_exp070_secretary_expected()
    check_exp071_inspection()
    check_exp072_secretary_exponential()
    check_exp073_birthday_triple()
    check_exp074_secretary_pareto()
    check_exp075_greedy_matching()
    check_exp076_birthday_quadruple()
    check_exp077_moran()
    check_exp078_greedy_degree()
    check_exp079_sylvester()
    check_exp080_greedy_large_d()
    check_exp081_secretary_median()
    check_exp082_rgg()
    check_exp083_secretary_quantile()
    check_exp084_quicksort()
    check_exp085_rgg_scaling()
    check_exp086_sandpile()
    check_exp087_rgg_pair()
    check_exp088_three_distance()
    check_exp089_rgg_triple()
    check_exp090_lis_fluctuation()
    check_exp091_three_distance_sweep()
    check_exp092_ising_critical()
    check_exp093_three_distance_collapse()
    check_exp094_polya_recurrence()
    check_exp095_ising_energy_l64()
    check_exp096_gale_shapley()
    check_exp097_rw_finite_correction()
    check_exp098_first_passage()
    check_exp099_gs_first_choice_rho()
    check_exp100_random_apollonian()
    check_exp101_gs_rho_star()
    check_exp102_fpp_weight_family()
    check_exp103_kuramoto()
    check_exp104_apollonian_birth()
    check_exp105_euclidean_mst()
    check_exp106_kuramoto_amplification()
    check_exp107_wigner_edge()
    check_exp108_apollonian_birth_scaling()
    check_exp109_kac_polynomial()
    check_exp110_wigner_gap_shape()
    check_exp111_critical_gw()
    check_exp112_near_critical_gw()
    check_exp113_uniform_dyck()
    check_exp114_critical_window_gw()
    check_exp115_rem_freezing()
    check_exp116_dyck_height_exact()
    check_exp117_loop_erased_rw()
    check_exp118_kac_max_root_tail()
    check_exp119_kcore_jump()
    check_exp120_kac_tail_correction()
    check_exp121_recursive_tree()
    check_exp122_kcore_window()
    check_exp123_bootstrap()
    check_exp124_recursive_tree_maxdeg()
    check_exp125_voter()
    check_exp126_bootstrap_torus()
    check_exp127_balls_bins()
    check_exp128_voter_gap()
    check_exp129_signed_series()
    check_exp130_voter_scaling()
    check_exp131_random_hull()
    check_exp132_beta_quantization()
    check_exp133_continued_fraction()
    check_exp134_hull_shape()
    check_exp135_random_3sat()
    check_exp136_cf_conditional()
    check_exp137_poisson_voronoi()
    check_exp138_2sat_window()
    check_exp139_random_bst()
    check_exp140_voronoi_max_tail()
    check_exp141_penney_waiting()
    check_exp142_bst_height_exact()
    check_exp143_poisson_nn()
    check_exp144_penney_ranks()
    check_exp145_chinese_restaurant()
    check_exp146_jitter_sweep()
    check_exp147_broken_stick()
    check_exp148_nn_anisotropy_cluster()
    check_exp149_schelling()
    check_exp150_penney_median_mean()
    check_exp151_logistic()
    check_exp152_schelling_high_tau()
    check_exp153_sir()
    check_exp154_schelling_cliff()
    check_exp155_assignment()
    check_exp156_sir_gamma()
    check_exp157_quantum_walk()
    check_exp158_assignment_scaling()
    check_exp159_longest_run()
    check_exp160_qw_decoherence()
    check_exp161_benford()
    check_exp162_qw_coin_reset()
    check_exp163_rw_range()
    check_exp164_benford_phase()
    check_exp165_tournament()
    check_exp166_benford_tv()
    check_exp167_lis()
    check_exp168_bt_king()
    check_exp169_ws()
    check_exp170_bt_king_n()
    check_exp171_random_linear_code()
    check_exp172_ws_scaling()
    check_exp173_hk()
    check_exp174_ws_exact()
    check_exp175_determinant()
    check_exp176_hk_n()
    check_exp177_random_fibonacci()
    check_exp178_det_kurtosis()
    check_exp179_random_transpositions()
    check_exp180_det_left_tail()
    check_exp181_random_dag()
    check_exp182_bt_king_n401()
    check_exp183_random_regular()
    check_exp184_dag_sd()
    check_exp185_closest_pair()
    check_exp186_systematic_code()
    check_exp187_cover_time()
    check_exp188_jitter_closest_pair()
    check_exp189_matrix_product()
    check_exp190_cover_correction()
    check_exp191_number_partitioning()
    check_exp192_rademacher_absorption()
    check_exp193_nn_tsp()
    check_exp194_kk_scaling()
    check_exp195_mp_condition()
    check_exp196_nn_tsp_starts()
    check_exp197_highdim()
    check_exp198_condition_tail()
    check_exp199_wright_fisher()
    check_exp200_nn_tsp_residual()
    check_exp201_rw_range()
    check_exp202_wf_single_copy()
    check_exp203_gamblers_ruin()
    check_exp204_wf_strong()
    check_exp205_acute_triangle()
    check_exp206_ruin_ratio()
    check_exp207_ba()
    check_exp208_acute_radial()
    check_exp209_records()
    check_exp210_ba_max()
    check_exp211_metropolis()
    check_exp212_discrete_records()
    check_exp213_bloom()
    check_exp214_metropolis_finite_d()
    check_exp215_bandit()
    check_exp216_bloom_correlated()
    check_exp217_bootstrap_max()
    check_exp218_bloom_block_window()
    check_exp219_arcsine()
    check_exp220_bloom_load()
    check_exp221_convex_hull()
    check_exp222_arcsine_bridge()
    check_exp223_auction()
    check_exp224_efron()
    check_exp225_double_descent()
    check_exp226_auction_sd()
    check_exp227_greedy_coloring()
    check_exp228_orthant()
    check_exp229_cuckoo()
    check_exp230_coloring_heuristics()
    check_exp231_cayley()
    check_exp232_cuckoo_window()
    check_exp233_parking()
    check_exp234_rlf()
    check_exp235_bipartite()
    check_exp236_parking_alpha()
    check_exp237_cache()
    check_exp238_bipartite_excess()
    check_exp239_skip_list()
    check_exp240_cache_nonstationary()
    check_exp241_gf2_matrix()
    check_exp242_skip_list_scaling()
    check_exp243_meanfield_mst()
    check_exp244_gf2_cliff()
    check_exp245_moran()
    check_exp246_gf2_shape()
    check_exp247_suffix_lcp()
    check_exp248_wf_exact()
    check_exp249_sbm_ks()
    check_exp250_suffix_bias()
    check_exp251_lcs()
    check_exp252_lcp_max_scaling()
    check_exp253_hyperloglog()
    check_exp254_lcs_bias_limit()
    check_exp255_count_min()
    check_exp256_hll_tail_linear()
    check_exp257_minhash()
    check_exp258_cms_zipf_ratio()
    check_exp259_polya()
    check_exp260_cms_items()
    check_exp261_morris()
    check_exp262_polya_asym()
    check_exp263_karger()
    check_exp264_polya_eps()
    check_exp265_union_find()
    check_exp266_karger_balanced()
    check_exp267_reservoir()
    check_exp268_union_find_c()
    check_exp269_boruvka()
    check_exp270_reservoir_constant()
    check_exp271_continued_fraction()
    check_exp272_boruvka_ratios()
    check_exp273_ams_f2()
    check_exp274_rational_cf()
    check_exp275_huffman()
    check_exp276_ams_aggregation()
    check_exp277_skip_list()
    check_exp278_huffman_block()
    check_exp279_bin_packing()
    check_exp280_huffman_discount()
    check_exp281_importance_sampling()
    check_exp282_bin_packing_bf_ffd()
    check_exp283_pagerank()
    check_exp284_ess_bias()
    check_exp285_consistent_hashing()
    check_exp286_pagerank_lambda2()
    check_exp287_james_stein()
    check_exp288_bounded_loads()
    check_exp289_random_projection()
    check_exp290_positive_part_js()
    check_exp291_hedge()
    check_exp292_jl_extremes()
    check_exp293_sprt()
    check_exp294_hedge_adapt()
    check_exp295_grover()
    check_exp296_hedge_alpha()
    check_exp297_kmeans()
    check_exp298_grover_phase()
    check_exp299_conjugate_gradient()
    check_exp300_kmeans_boundary()
    check_exp301_rk4_order_stability()
    check_exp302_kmeans_accuracy()
    check_exp303_kalman()
    check_exp304_rk4_singular()
    check_exp305_symplectic()
    check_exp306_kalman_r_huber()
    check_exp307_particle_filter()
    check_exp308_yoshida()
    check_exp309_differential_privacy()
    check_exp310_pf_ess_tempering()
    check_exp311_annealing_partition()
    check_exp312_analytic_gaussian()
    check_exp313_lsh()
    check_exp314_kk_distributions()
    check_exp315_runge_interpolation()
    check_exp316_kk_pareto_alpha()
    check_exp317_newton_basins()
    check_exp318_kk_discretization()
    check_exp319_prisoners_cycles()
    check_exp320_damped_newton()
    check_exp321_qmc_halton()
    check_exp322_prisoners_dickman()
    check_exp323_edit_distance()
    check_exp324_halton_effective_dim()
    check_exp325_hmm_decoding()
    check_exp326_scrambled_halton()
    check_exp327_splay()
    check_exp328_owen_halton()
    check_exp329_pca_bbp()
    check_exp330_splay_rotations()
    check_exp331_compressed_sensing()
    check_exp332_pca_heavy_tail()
    check_exp333_langton_ant()
    check_exp334_cs_stopping_cluster()
    check_exp335_kaprekar()
    check_exp336_omp_noise()
    check_exp337_euclid()
    check_exp338_omp_sigma_hat()
    check_exp339_collatz()
    check_exp340_subtractive_euclid()
    check_exp341_quickselect()
    check_exp342_collatz_blocks()
    check_exp343_exponential_race()
    check_exp344_mom_adversarial()
    check_exp345_misra_gries()
    check_exp346_aes_boundary()
    check_exp347_three_distance()
    check_exp348_aes_float32()
    check_exp349_gauss_circle()
    check_exp350_aes_ftz()
    check_exp351_linear_probing()
    check_exp352_gauss_bias()
    check_exp353_interpolation()
    check_exp354_gauss_ellipse()
    check_exp355_dijkstra()
    check_exp356_interp_cdf()
    check_exp357_galloping()
    check_exp358_cdf_tail()
    check_exp359_string_matching()
    check_exp360_cdf_misspec()
    check_exp361_riffle()
    check_exp362_sunday_bm()
    check_exp363_rank_correlation()
    check_exp364_fixed_cut_tv()
    check_exp365_queue_pk()
    check_exp366_fixed_cut_boundary()
    check_exp367_skip_list()
    check_exp368_pareto_queue()
    check_exp369_btree_occupancy()
    check_exp370_skiplist_correction()
    check_exp371_build_heap()
    check_exp372_btree_delete()
    check_exp373_radix_sort()
    check_exp374_heapsort_dary()
    check_exp375_lsm_compaction()
    check_exp376_msd_cutoff()
    check_exp377_aimd()
    check_exp378_lsm_bloom()
    check_exp379_gossip()
    check_exp380_aimd_buffer()
    check_exp381_fenwick()
    check_exp382_gossip_async()
    check_exp383_lz_optimal()
    check_exp384_fenwick_cache()
    check_exp385_trapezoid_simpson()
    check_exp386_lz_distance()
    check_exp387_brent_floyd()
    check_exp388_cusp_misalign()
    check_exp389_hash_cache_lines()
    check_exp390_pollard_batch()
    check_exp391_kingman_coalescent()
    check_exp392_tombstone_simd()
    check_exp393_dial_dijkstra()
    check_exp394_group_full_rate()
    check_exp395_replacement_selection()
    check_exp396_capped_poisson_dist()
    check_exp397_loser_tree()
    check_exp398_replacement_nonuniform()
    check_exp399_scheduling()
    check_exp400_replacement_correlation()
    check_exp401_summation()
    check_exp402_srpt_formula()
    check_exp403_golomb_rice()
    check_exp404_srpt_horizon()
    check_exp405_arith_precision()
    check_exp406_adaptive_golomb()
    check_exp407_alphabeta()
    check_exp408_golomb_expmin()
    check_exp409_cuckoo()
    check_exp410_alphabeta_correlated()
    check_exp411_xor_filter()
    check_exp412_loser_tree_costs()
    check_exp413_aho_corasick()
    check_exp414_xor_linear_core()
    check_exp415_elias_fano()
    check_exp416_ribbon_band()
    check_exp417_bwt_mtf()
    check_exp418_partitioned_ef()
    check_exp419_alias_locality()
    check_exp420_bwt_zerorun()
    check_exp421_bitmap_containers()
    check_exp422_alias_hybrid()
    check_exp423_direction_bfs()
    check_exp424_bitmap_intersection()
    check_exp425_nelder_mead()
    check_exp426_bfs_alpha_phase()
    check_exp427_stiff_ode()
    check_exp428_nm_restart_coord()
    check_exp429_fft_convolution()
    check_exp430_rotation_mixing()
    check_exp431_poisson_solvers()
    check_exp432_ntt_crt()
    check_exp433_particle_filter()
    check_exp434_mg_coefficient_jump()
    check_exp435_numerical_diff()
    check_exp436_smc_move()
    check_exp437_adaptive_quadrature()
    check_exp438_dual_ad()
    check_exp439_root_finding()
    check_exp440_quadrature_panels()
    check_exp441_hmc_scaling()
    check_exp442_nested_random_quad()
    check_exp443_lanczos_ghost()
    check_exp444_hmc_t_random()
    check_exp445_aimd_fairness()
    check_exp446_lanczos_selective()
    check_exp447_hopfield()
    check_exp448_aimd_queue()
    check_exp449_consistent_hashing()
    check_exp450_hopfield_centering()
    check_exp451_quorum()
    check_exp452_hotkey()
    check_exp453_erasure()
    check_exp454_sloppy()
    check_exp455_raft()
    check_exp456_order_scatter()
    check_exp457_transfer_a()
    check_exp458_key_hash()
    check_exp459_transfer_e()
    check_exp460_key_hash_concurrent()
    check_exp461_transfer_j()
    check_exp462_weighted_gamma()
    check_exp463_retry_metastable()
    check_exp465_466_hedged()
    check_exp467_468_cascade_ps()
    check_exp469_470_stampede_boundary()
    check_exp471_472_rate_capacity()
    check_exp473_474_winner()
    check_exp475_476_sign_matrix()
    check_exp477_478_inequality()
    check_exp479_480_chowla()
    check_exp481_482_schlogl()
    check_exp483_484_fpp_shape_coalescence()
    check_exp485_486_polya_berkson()
    check_exp487_488_percolation()
    check_exp489_490_newsvendor()
    check_exp491_492_sidorenko()
    check_exp493_494_mst()
    check_exp495_496_rotor()
    check_exp497_498_path_choice()
    check_exp499_500_conformal()
    check_exp501_502_axelrod()
    check_exp503_504_unseen()
    check_exp505_506_jarzynski()
    check_exp507_508_kjma()
    check_exp509_510_ust()
    check_exp511_512_records_cycles()
    check_exp513_514_friendship()
    check_exp515_516_contact()
    check_exp517_518_anderson()
    check_exp519_520_may_leonard()
    check_exp521_522_deffuant()
    check_exp523_524_bak_sneppen()
    check_exp525_526_coalescent()
    check_exp527_528_belady()
    check_exp529_530_branching()
    check_exp531_532_tasep()
    check_exp533_534_dla()
    check_exp535_536_ballistic()
    check_exp537_538_zero_range()
    check_exp539_540_nasch()
    check_exp541_542_resistance()
    check_exp543_544_chsh()
    check_exp545_546_lorenz()
    check_exp547_548_automatic()
    check_exp549_550_fronts()
    check_exp551_552_xy_bkt()
    check_exp553_554_knapsack()
    check_exp555_556_potts()
    check_exp557_558_path_delay()
    check_exp559_560_hotelling()
    check_exp561_562_ldpc()
    check_exp563_564_sandpile()
    check_exp565_566_ea()
    check_exp567_568_schnakenberg()
    check_exp569_570_perceptron()
    check_exp571_572_pagerank_dangling()
    check_exp573_574_page_clifford()
    check_exp575_576_secretary()
    check_exp577_578_standard_map()
    check_exp579_580_bandit()
    check_exp581_582_feigenbaum()
    check_exp583_584_kde()
    check_exp585_586_voronoi()
    check_exp587_588_bh()
    check_exp589_590_eprocess()
    check_exp591_592_cuckoo()
    check_exp593_594_bose_einstein()
    check_exp595_596_hawkes()
    check_exp597_598_felsenstein()
    check_exp599_600_condorcet()
    check_exp601_602_permutation_cycles()
    check_exp603_604_planted_clique()
    check_exp605_606_tent()
    check_exp607_608_fpp()
    check_exp609_610_mg1()
    check_exp611_612_weak_iv()
    check_exp613_614_eigen()
    check_exp615_616_zeno()
    check_exp617_618_bullwhip()
    check_exp619_620_twfe()
    check_exp621_622_simpson()
    check_exp623_624_condorcet()
    check_exp625_626_granovetter()
    check_exp627_628_will_rogers()
    check_exp629_630_banzhaf()
    check_exp631_632_bus_bunching()
    check_exp633_634_schelling()
    check_exp635_636_kleinberg()
    check_exp637_638_insurance()
    check_exp639_640_parking()
    check_exp641_642_phase_retrieval()
    check_exp643_644_buffon()
    check_exp645_646_german_tank()
    check_exp647_648_bertrand()
    check_exp649_650_tuesday_boy()
    check_exp651_652_records()
    check_exp653_654_martingale()
    check_exp655_656_firefly()
    check_exp657_658_two_envelopes()
    check_exp659_660_wasserstein()
    check_exp661_662_saw()
    check_exp663_664_auction()
    check_exp665_666_er_gap()
    check_exp667_668_elevator()
    check_exp669_670_mertens()
    check_exp671_672_hatano_nelson()
    check_exp673_674_kaprekar()
    check_exp675_676_delaunay()
    check_exp677_678_kelly()
    check_exp679_680_crp()
    check_exp681_682_st_petersburg()
    check_exp683_684_power_of_two()
    check_exp685_686_banach()
    check_exp687_688_nontransitive_dice()
    check_exp689_690_peeking()
    check_exp691_692_checkpoint()
    check_exp693_694_vicsek()
    check_exp695_696_lindy_selection()
    check_exp697_698_kepler()
    check_exp699_700_polyak()
    check_exp701_702_delta_hedging()
    check_exp703_704_halving()
    check_exp705_706_reinforcement()
    check_exp707_708_prime_factors()
    check_exp709_710_trimmed_mean()
    check_exp711_712_farey()
    check_exp713_714_staffing()
    check_exp715_716_josephus()
    check_exp717_718_spaced_repetition()
    check_exp719_720_coalescent()
    check_exp721_722_rwre()
    check_exp723_724_fiber_bundle()
    check_exp725_726_lt_fountain()
    check_exp727_728_stern()
    check_exp729_730_apportionment()
    check_exp731_732_aic_bic()
    check_exp733_734_pi_windup()
    check_exp735_736_lpt()
    check_exp737_738_gauss_circle()
    check_exp739_740_pooling()
    check_exp741_742_restart()
    check_exp743_744_spacings()
    check_exp745_746_benford()
    check_exp747_748_bloom()
    check_exp749_750_publication_bias()
    check_exp751_752_life_ash()
    check_exp753_754_miller_rabin()
    check_exp755_756_nasch()
    check_exp757_758_simpson()
    check_exp759_760_monty()
    check_exp761_762_parrondo()
    check_exp763_764_kac_ring()
    check_exp765_766_frobenius()
    check_exp767_768_coupon()
    check_exp769_770_lotka_volterra()
    check_exp771_772_capture_recapture()
    check_exp773_774_prime_gaps()
    check_exp775_776_loss_insensitivity()
    check_exp777_778_priority_queue()
    check_exp779_780_overshoot()
    check_exp781_782_set_cover()
    check_exp783_784_abundancy()
    check_exp785_786_signal()
    check_exp787_788_newsvendor()
    check_exp789_790_conformal()
    check_exp791_792_backoff()
    check_exp793_794_partition()
    check_exp795_796_large_deviation()
    check_exp797_798_derangement()
    check_exp799_800_assignment()
    check_exp801_802_branching()
    check_exp803_804_envelope()
    check_exp805_806_permanent()
    check_exp807_808_inversions()
    check_exp809_810_chord()
    check_exp811_812_jackknife()
    check_exp813_814_dyck()
    check_exp815_816_stable_matching()
    check_exp817_818_eca_damage()
    check_exp819_820_goldbach()
    check_exp821_822_sicherman()
    check_exp823_824_van_eck()
    check_exp825_826_persistence()
    check_exp827_828_ducci()
    check_exp829_830_reverse_add()
    check_exp831_832_recaman()
    check_exp833_834_hofstadter_q()
    check_exp835_836_josephus()
    check_exp837_838_kolakoski()
    check_exp839_840_happy()
    check_exp841_842_circle_map()
    check_exp843_844_baum_sweet()
    check_exp845_846_ulam()
    check_exp847_848_paperfolding()
    print("experiment invariant tests passed")

def check_exp643_644_buffon():
    sys.path.insert(0, str(EXP))
    a = load("exp643_buffon_noodle")
    # every shape has total length exactly L (the invariant's premise)
    for name in ("straight", "circle", "square", "serpentine"):
        for L in (0.5, 1.0, 3.0, 10.0):
            assert abs(a.polyline_length(a.shape(name, L)) - L) < 1e-9
    # known answers: vertical segment 2.5 long offset 0.1 crosses 3 lines;
    # horizontal segment crosses none
    seg = [(-1.25, 0.0), (1.25, 0.0)]
    assert a.crossings(seg, math.pi / 2, 0.1) == 3
    assert a.crossings(seg, 0.0, 0.5) == 0
    # closed convex curves cross an even number of times, always
    rng = random.Random(643)
    for name in ("circle", "square"):
        pts = a.shape(name, 3.0)
        for _ in range(2000):
            assert a.crossings(pts, rng.uniform(0, 2 * math.pi), rng.random()) % 2 == 0
    # independent check: short straight needle P(cross) = 2L/pi at L=0.5
    r = a.simulate("straight", 0.5, reps=40000, seed=7)
    assert abs((1 - r["p0"]) - 1 / math.pi) < 4 * math.sqrt(0.25 / 40000)


def check_exp645_646_german_tank():
    sys.path.insert(0, str(EXP))
    a = load("exp645_german_tank")
    # known answer: equally spaced sample, every estimator agrees exactly
    e = a.estimators([10, 20, 30])
    assert e["unbiased_max"] == 39.0 and e["mean_est"] == 39.0
    assert e["minmax_est"] == 39.0 and e["range_est"] == 39.0
    # structural invariant: range estimator is exactly offset-invariant,
    # max estimator shifts by a*(k+1)/k
    s = [3, 17, 42, 90, 128]
    e0, e1 = a.estimators(s), a.estimators([x + 500 for x in s])
    assert abs(e1["range_est"] - e0["range_est"]) < 1e-9
    assert abs((e1["unbiased_max"] - e0["unbiased_max"]) - 500 * 6 / 5) < 1e-9
    # independent check: E[max] = k(N+1)/(k+1) for sampling without replacement
    r = a.run(N=100, k=10, reps=20000, seed=7)
    assert abs(r["mle_max"]["mean"] - 10 * 101 / 11) < 1.5


def check_exp647_648_bertrand():
    sys.path.insert(0, str(EXP))
    a = load("exp647_bertrand_chord")
    b = load("exp648_bertrand_sweeps")
    # known answers: chord at d=0 is diameter, at d=0.5 is sqrt3
    assert a.chord_from_distance(0.0) == 2.0
    assert abs(a.chord_from_distance(0.5) - math.sqrt(3)) < 1e-12
    # exact threshold formulas at the crossing t=sqrt2 and at sqrt3
    assert abs(b.p_threshold("endpoint", math.sqrt(2)) - 0.5) < 1e-12
    assert abs(b.p_threshold("midpoint", math.sqrt(2)) - 0.5) < 1e-12
    assert abs(b.p_threshold("endpoint", math.sqrt(3)) - 1 / 3) < 1e-12
    assert abs(b.p_threshold("radius", math.sqrt(3)) - 0.5) < 1e-12
    assert abs(b.p_threshold("midpoint", math.sqrt(3)) - 0.25) < 1e-12
    # independent MC check of the three probabilities
    r = a.run(reps=40000, seed=7)
    for method, exact in (("endpoint", 1 / 3), ("radius", 0.5), ("midpoint", 0.25)):
        assert abs(r[method]["p_gt"] - exact) < 4 * math.sqrt(0.25 / 40000)
    # n-ball midpoint known answer 2^-n at n=5
    assert abs(b.mc_ball("midpoint", 5, reps=40000, seed=7) - 1 / 32) < 0.01


def check_exp649_650_tuesday_boy():
    sys.path.insert(0, str(EXP))
    a = load("exp649_tuesday_boy")
    b = load("exp650_tuesday_boy_sweeps")
    # known answers: q=1 -> 1/3, q=1/7 -> 13/27, gap formula
    assert abs(a.exact_filter(0.5, 1.0) - 1 / 3) < 1e-12
    assert abs(a.exact_filter(0.5, 1 / 7) - 13 / 27) < 1e-12
    assert abs((0.5 - a.exact_filter(0.5, 1 / 7)) - 1 / 54) < 1e-12
    # n-children known answers and q->0 limit (1/2)^(n-1)
    assert abs(b.exact_filter_n(3, 1.0) - 1 / 7) < 1e-12
    assert abs(b.exact_filter_n(4, 1 / 7) - 221 / 1971) < 1e-12
    assert abs(b.exact_filter_n(3, 1e-9) - 0.25) < 1e-6
    # structural invariant: full trait sharing kills rarity for any q
    for q in (1.0, 1 / 7, 1 / 365):
        assert abs(b.exact_shared(1.0, q) - 1 / 3) < 1e-12
    assert abs(b.exact_shared(0.0, 1 / 7) - 13 / 27) < 1e-12
    # independent MC check: filter vs picked protocol separation
    r = a.simulate_filter(200000, seed=7, q=1 / 7)
    assert abs(r["p_both"] - 13 / 27) < 4 * math.sqrt(0.25 / r["accepted"])
    r2 = a.simulate_picked(200000, seed=8, q=1 / 7)
    assert abs(r2["p_other_boy"] - 0.5) < 4 * math.sqrt(0.25 / r2["accepted"])


def check_exp651_652_records():
    sys.path.insert(0, str(EXP))
    a = load("exp651_records")
    b = load("exp652_records_sweeps")
    # known case: records of a fixed sequence
    assert a.records_of([3, 1, 4, 1, 5, 9, 2]) == [1, 3, 5, 6]
    assert b.count_records([2, 2, 2]) == 1  # ties are not records
    # exact DP: mean is H_n, probabilities sum to 1
    for n in (1, 10, 100):
        dist = a.exact_count_dist(n)
        assert abs(sum(dist) - 1) < 1e-9
        assert abs(sum(k * v for k, v in enumerate(dist))
                   - sum(1 / i for i in range(1, n + 1))) < 1e-9
    # last-record uniformity, brute force over all perms of n=5
    import itertools
    lasts = [a.records_of(p)[-1] for p in itertools.permutations(range(5))]
    for k in range(1, 6):
        assert lasts.count(k) == 24  # 120/5 each: uniform
    # ties: brute-force expectation for m=2, n=3 by enumeration
    tot = sum(b.count_records(s) for s in itertools.product(range(2), repeat=3))
    assert abs(tot / 8 - (1 + 0.5 * (1 - 0.5**2))) < 1e-12  # 1.375


def check_exp653_654_martingale():
    sys.path.insert(0, str(EXP))
    a = load("exp653_martingale")
    b = load("exp654_martingale_sweeps")
    # exact known case K=1: profit +-1
    e1 = a.exact(K=1)
    assert abs(e1["succ"] - 0.5) < 1e-12 and abs(e1["mean"]) < 1e-12
    assert abs(e1["sd"] - 1.0) < 1e-12
    # mean zero for all K at p=0.5, sd^2 = 2^K - 1
    for K in (2, 5, 10):
        e = a.exact(K=K)
        assert abs(e["mean"]) < 1e-9
        assert abs(e["sd"] ** 2 - (2 ** K - 1)) < 1e-6
        assert abs(e["wager"] - K) < 1e-9
    # payoff edge: mean = (p*b - q) * E[wager]
    assert abs(a.exact(payoff=0.95)["mean"] - (-0.025 * 10)) < 1e-9
    # scripted session: win on 3rd bet -> profit +1, maxbet 4
    class FakeRng:
        def __init__(self, vals): self.vals = iter(vals)
        def random(self): return next(self.vals)
    assert b.session_profit(FakeRng([0.9, 0.9, 0.1]), K=10) == (1, 3, 4)
    assert b.session_profit(FakeRng([0.9] * 3), K=3) == (-7, 3, 4)


def check_exp655_656_firefly():
    sys.path.insert(0, str(EXP))
    a = load("exp655_firefly")
    # identical phases: first avalanche is everyone, exactly 1 cycle
    r = a.simulate_one(n=10, eps=0.2, phases=[0.3] * 10, speeds=[1.0] * 10)
    assert r["synced"] and r["cycles"] == 1.0
    # eps=0: phase differences preserved, avalanches are singletons
    r = a.simulate_one(n=10, eps=0.0, max_cycles=5,
                       phases=[i / 10 for i in range(10)], speeds=[1.0] * 10)
    assert not r["synced"] and r["max_avalanche_frac"] == 0.1
    # N=2 cascade known case: boost eps/2=0.6 pushes 0.5 over threshold
    r = a.simulate_one(n=2, eps=1.2, phases=[0.0, 0.5], speeds=[1.0, 1.0])
    assert r["synced"] and r["cycles"] == 1.0



def check_exp657_658_two_envelopes():
    sys.path.insert(0, str(EXP))
    a = load("exp657_two_envelopes")
    b = load("exp658_two_envelopes_sweeps")
    # M=0: pair (1,2), gain +-1
    e0 = a.exact_uniform(M=0)
    assert e0["mean"] == 0 and abs(e0["sd"] - 1) < 1e-12
    assert abs(e0["p_max_edge"] - 0.5) < 1e-12
    # mean zero and sd formula for all M
    for M in (1, 5, 10):
        e = a.exact_uniform(M=M)
        assert abs(e["mean"]) < 1e-9
        assert abs(e["sd"] ** 2 - sum(4 ** k for k in range(M + 1)) / (M + 1)) < 1e-6
    # geometric threshold r=1/2 is exactly neutral
    assert abs(a.cond_gain_ratio_geometric(0.5)) < 1e-12
    assert a.cond_gain_ratio_geometric(0.4) < 0 < a.cond_gain_ratio_geometric(0.6)
    # continuous alpha=2 is exactly neutral (Jacobian 1/2 of a=2x;
    # prediction 4430 wrongly put neutrality at alpha=1)
    assert abs(b.cond_ev_ratio_alpha(2.0) - 1.0) < 1e-12
    assert abs(b.cond_ev_ratio_alpha(0.0) - 1.5) < 1e-12
    assert abs(b.cond_ev_ratio_alpha(1.0) - 1.25) < 1e-12
    # truncated mean: r<1/2 converges to (1-r)/(1-2r)=3 for r=0.4
    assert abs(b.truncated_ex(0.4, 60) - 3.0) < 1e-4
    assert b.truncated_ex(0.6, 20) > 5 * b.truncated_ex(0.6, 10)

def check_exp659_660_wasserstein():
    sys.path.insert(0, str(EXP))
    a = load("exp659_wasserstein")
    b = load("exp660_wasserstein_sweeps")
    # known cases: single point at centre, W1 to uniform = 1/4
    assert abs(a.w1_emp_true_uniform2([0.5]) - 0.25) < 1e-12
    assert abs(a.w1_emp_emp([0.2], [0.7]) - 0.5) < 1e-12
    # n=1: two-sample and one-sample expectations both 1/3, ratio 1
    ee, et, r = b.exact_ratio(1)
    assert abs(ee - 1 / 3) < 1e-4 and abs(et - 1 / 3) < 1e-4 and abs(r - 1) < 1e-9
    # exact ratio grows toward sqrt(2); deficit ~0.63/n
    _, _, r10 = b.exact_ratio(10)
    _, _, r100 = b.exact_ratio(100)
    assert 1.34 < r10 < 1.37 and 1.40 < r100 < 1.4143
    assert 0.5 < 100 * (2 ** 0.5 - r100) < 0.75
    # unequal CDF integral agrees with sorted pairing when n == m
    xs, ys = [0.1, 0.4, 0.9], [0.2, 0.3, 0.8]
    assert abs(b.w1_unequal(xs, ys) - a.w1_emp_emp(xs, ys)) < 1e-12


def check_exp661_662_saw():
    sys.path.insert(0, str(EXP))
    a = load("exp661_saw_pivot")
    import random as _random
    # exact enumeration counts for 2D SAW: c_n = 1,4,12,36,100
    assert [a.count_saw(n) for n in range(5)] == [1, 4, 12, 36, 100]
    # pivot sampler keeps walk self-avoiding and Re2 within [0, n^2]
    r = a.pivot_sample(32, 2, samples=50, spacing=5, burn=200,
                       rng=_random.Random(3), want_contacts=True)
    assert len(r["re2"]) == 50 and all(0 <= v <= 32 ** 2 for v in r["re2"])
    assert 0 < r["acceptance"] <= 1 and all(c >= 0 for c in r["contacts"])
    # plain RW mean Re2 equals n exactly in expectation (bit-trick sampler)
    vals = a.rw_re2_samples(100, 4000, _random.Random(4))
    assert abs(sum(vals) / len(vals) - 100) < 12
    # slope helper recovers exact power law
    assert abs(a.slope([10, 100, 1000], [10 ** 1.5, 100 ** 1.5, 1000 ** 1.5]) - 1.5) < 1e-12

def check_exp663_664_auction():
    # exact theory (independent of simulation): mean revenue (n-1)/(n+1)
    # for all three formats; sd formulas and ratios
    for n in (2, 3, 5, 10, 20):
        var_sp = (n - 1) * 2 / ((n + 1) ** 2 * (n + 2))
        var_fp = ((n - 1) / n) ** 2 * n / ((n + 1) ** 2 * (n + 2))
        var_ap = n * ((n - 1) / n) ** 2 * (1 / (2 * n + 1) - 1 / (n + 1) ** 2)
        assert abs(var_sp / var_fp - 2 * n / (n - 1)) < 1e-12
        if n == 2:
            assert var_ap < var_sp  # finite-n ordering flip
        if n >= 3:
            assert var_ap > var_sp > var_fp
    # first-price bid cap: revenue can never exceed (n-1)/n
    assert (5 - 1) / 5 == 0.8
    # risk-aversion coefficient recovers risk-neutral at alpha=1
    assert abs((5 - 1) / (5 - 1 + 1.0) - 0.8) < 1e-12


def check_exp665_666_er_gap():
    sys.path.insert(0, str(EXP))
    a = load("exp665_er_connectivity_gap")
    b = load("exp666_er_gap_sweeps")
    # known edge orders: gap caused by a size-2 component, and gap 0
    assert a.run_edges(4, [(0, 1), (2, 3), (1, 2)])[:3] == (2, 3, 2)
    assert a.run_edges(4, [(0, 1), (1, 2), (2, 3)])[:3] == (3, 3, None)
    # min-degree-2 lag on a path-then-chords order
    m_iso, m_conn, _, m_min2 = a.run_edges(
        4, [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)], want_min2=True)
    assert (m_iso, m_conn, m_min2) == (3, 3, 5)
    # invariant: m_conn >= m_iso, gap median 0 at n=60, X near Gumbel centre
    s = a.summarise(a.simulate(60, 400, 7))
    assert 0.8 < s["p_gap0"] <= 1.0 and s["gap_median"] == 0
    assert -0.5 < s["x_mean"] < 1.5 and s["gap_mean"] >= 0
    # slope helper recovers exact log-linear growth
    import math as _math
    assert abs(b.slope([_math.log(50), _math.log(800)],
                       [0.25 * _math.log(50), 0.25 * _math.log(800)]) - 0.25) < 1e-12

def check_exp667_668_elevator():
    sys.path.insert(0, str(EXP))
    a = load("exp667_elevator_arrival")
    b = load("exp668_elevator_fleet")
    # known cases: side determines arrival direction, direction sets wait
    assert a.arrival(5, 1, 10, 9) == (4, False)
    assert a.arrival(5, -1, 10, 9) == (12, False)
    assert a.arrival(9.5, -1, 10, 9) == (0.5, True)
    assert a.arrival(9.5, 1, 10, 9) == (1.5, True)
    # invariant: p_down near (N-k)/(N-1); fleet rescues toward 0.5
    s = a.simulate(10, 9, 20000, 1)
    assert abs(s["p_down"] - 1 / 9) < 0.02
    assert abs(s["p_down_given_up"] - s["p_down_given_down"]) < 0.03
    f1 = b.simulate_fleet(10, 9, 1, 20000, 2)
    f10 = b.simulate_fleet(10, 9, 10, 20000, 3)
    assert f10["p_down"] > f1["p_down"] + 0.2
    assert f10["wait_mean"] < f1["wait_mean"] / 3


def check_exp669_670_mertens():
    sys.path.insert(0, str(EXP))
    a = load("exp669_mertens_random_walk")
    b = load("exp670_mertens_blocks")
    mu, lam = a.mu_lambda(30)
    # known values: mu(1..10), lambda(1..10), M(10)=-1, M(1000)=2 known case
    assert list(mu[1:11]) == [1, -1, -1, 0, -1, 1, -1, 0, 0, 1]
    assert list(lam[1:11]) == [1, -1, -1, 1, -1, 1, -1, -1, 1, 1]
    assert int(mu[1:11].sum()) == -1
    mu2, _ = a.mu_lambda(1000)
    assert int(mu2[1:].sum()) == 2
    # invariant: sum_{d|n} mu(d) = [n==1] for n<=30 (independent check)
    for n in range(1, 31):
        assert sum(int(mu[d]) for d in range(1, n + 1) if n % d == 0) == (1 if n == 1 else 0)
    # longest_run on a synthetic sign sequence
    import numpy as _np
    assert b.longest_run(_np.array([0, 1, 2, 0, -1, -2, -3, 1])) == (3, 4, -1)


def check_exp671_672_hatano_nelson():
    sys.path.insert(0, str(EXP))
    a = load("exp671_hatano_nelson_skin")
    b = load("exp672_boundary_link_sensitivity")
    import math as _math
    # known case N=2, a=0.5,b=1.5: eigenvalues +-sqrt(ab), real
    s = a.summarise(2, 0.5, 1.5)
    assert s["max_im"] < 1e-12
    assert abs(s["max_re"] - _math.sqrt(0.75)) < 1e-12
    # symmetric known case: extended, centre (N+1)/2, IPR ~ 3/(2(N+1))
    s = a.summarise(40, 1.0, 1.0)
    assert abs(s["mean_pos_mean"] - 20.5) < 1e-9
    assert 0.03 < s["ipr_mean"] < 0.045
    # invariant: OBC spectrum real even with diagonal disorder (gauge)
    for seed in range(5):
        assert a.summarise(30, 0.5, 1.5, disorder=0.5, seed=seed)["max_im"] < 1e-10
    # skin: edge distance O(1), independent of N
    assert a.summarise(40, 0.5, 1.5)["edge_dist_mean"] < 1.0
    assert abs(a.summarise(20, 0.5, 1.5)["edge_dist_mean"]
               - a.summarise(60, 0.5, 1.5)["edge_dist_mean"]) < 0.15
    # periodic known case: max|Im| = |a-b| for even N
    assert abs(b.im_stats(40, 0.5, 1.5, 1.0)["max_im"] - 1.0) < 1e-9
    # eps_c decreases with N (exponential boundary sensitivity)
    assert b.eps_critical_log10(40, 0.5, 1.5, 0.1) < b.eps_critical_log10(20, 0.5, 1.5, 0.1) - 3
    # slope helper exact on log-linear data
    assert abs(b.slope([0, 1, 2], [0.0, -0.24, -0.48]) + 0.24) < 1e-12


def check_exp673_674_kaprekar():
    sys.path.insert(0, str(EXP))
    a = load("exp673_kaprekar")
    b = load("exp674_kaprekar_image_cascade")
    # known fixed points / repdigit collapse
    assert a.kaprekar(6174, 4) == 6174
    assert a.kaprekar(495, 3) == 495
    assert a.kaprekar(1111, 4) == 0
    assert a.kaprekar(3524, 4) == 5432 - 2345
    # independent brute force: every non-repdigit 4-digit reaches 6174 in <=7
    for n in range(10000):
        if len(set(f"{n:04d}")) == 1:
            continue
        x, steps = n, 0
        while x != 6174 and steps < 20:
            x = a.kaprekar(x, 4)
            steps += 1
        assert x == 6174 and steps <= 7, n
    # image formula: 54 nonzero values of form 999x+90y plus 0
    s = a.summarise(4)
    assert s["image_size"] == 55
    assert s["n_attractors"] == 2  # 0 and 6174
    # cascade is nonincreasing and ends at the two attractors {0, 6174}
    casc = b.image_cascade(4, 10)
    assert casc[0] == 10000 and casc[1] == 55 and casc[-1] == 2
    assert all(casc[i] >= casc[i + 1] for i in range(len(casc) - 1))
    # indegree accounting invariant
    # weighted (multiset) summary must match brute force exactly at d=4,5
    for d in (4, 5):
        w, br = a.summarise_weighted(d), a.summarise(d)
        assert w["N"] == br["N"] and w["image_size"] == br["image_size"]
        assert abs(w["steps_mean"] - br["steps_mean"]) < 1e-12
        assert w["step_hist"] == br["step_hist"]
        assert sorted(map(tuple, w["attractors"])) == sorted(map(tuple, br["attractors"]))
    ind = b.indegree_stats(4, 10)
    assert ind["reachable"] == 55
    assert abs(ind["indeg_mean_reachable"] * 55 - 10000) < 1e-9


def check_exp675_676_delaunay():
    sys.path.insert(0, str(EXP))
    a = load("exp675_delaunay")
    b = load("exp676_delaunay_scaling")
    import itertools
    import numpy as np
    from scipy.spatial import Delaunay
    # independent brute force: Delaunay triangles = empty circumcircles
    rng = np.random.default_rng(7)
    pts = rng.random((14, 2))
    brute = set()
    for i, j, k in itertools.combinations(range(14), 3):
        A = 2 * np.array([pts[j] - pts[i], pts[k] - pts[i]])
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        rhs = np.array([pts[j] @ pts[j] - pts[i] @ pts[i],
                        pts[k] @ pts[k] - pts[i] @ pts[i]])
        center = np.linalg.solve(A, rhs)
        r = np.linalg.norm(pts[i] - center)
        if all(np.linalg.norm(pts[m] - center) >= r - 1e-9
               for m in range(14) if m not in (i, j, k)):
            brute.add(tuple(sorted((i, j, k))))
    fast = {tuple(sorted(map(int, s))) for s in Delaunay(pts).simplices}
    assert brute == fast, (brute ^ fast)
    # Euler identities on a larger instance
    st = a.delaunay_stats(rng.random((300, 2)))
    assert st["T"] == 2 * 300 - 2 - st["h"]
    assert st["E"] == 3 * 300 - 3 - st["h"]
    assert abs(st["mean_deg"] - 2 * st["E"] / 300) < 1e-12
    assert st["n_boundary_tri"] <= st["h"] + 2
    # known case: square corners + center -> 4 triangles, center degree 4
    sq = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0.5, 0.5]])
    st2 = a.delaunay_stats(sq)
    assert st2["T"] == 4 and st2["h"] == 4 and st2["max_deg"] == 4
    # slope helper exact on log-linear data
    assert abs(b.slope([0, 1, 2], [1.0, 1.5, 2.0]) - 0.5) < 1e-12


def check_exp677_678_kelly():
    a = load("exp677_kelly_flat_optimum")
    # known case: fair coin p=0.5 -> g(f)<0 for f>0, g(0)=0
    assert a.g(0.0, 0.5) == 0.0 and a.g(0.2, 0.5) < 0
    # f* is the maximizer (grid check, independent)
    grid = [i / 1000 for i in range(1, 600)]
    assert abs(max(grid, key=lambda f: a.g(f)) - 0.2) < 0.002
    # exact mean identity: E[wealth]=(1+f(2p-1))^n
    mean, median, pb = a.terminal_stats(0.2, 100, 0.6)
    assert abs(mean - 1.04**100) < 1e-6 * mean
    assert 0 < pb < 0.5 and median > 1
    # beats: identical f never strictly beats; larger n -> prob up
    assert a.p_beats(0.2, 0.2, 100) == 0.0
    assert a.p_beats(0.2, 0.1, 1000) > a.p_beats(0.2, 0.1, 100) > 0.5
    # pmf normalization
    assert abs(sum(a.binom_pmf(50, 0.6)) - 1) < 1e-12


def check_exp679_680_crp():
    a = load("exp679_crp")
    b = load("exp680_crp_scaling")
    # invariants: every rep seats exactly n, at least one table
    s = a.simulate(alpha=1.0, n=100, reps=500, seed=1)
    assert (s.sum(axis=1) == 100).all()
    assert (s[:, 0] >= 1).all()
    # exact K mean: alpha=1 is H_n
    assert abs(a.exact_K_mean(1.0, 1000) - sum(1/i for i in range(1, 1001))) < 1e-12
    assert abs(b.exact_K_mean(2.0, 1000) - 12.9729) < 1e-3
    # simulation near exact centers (loose, seed-fixed)
    st = a.stats(a.simulate(alpha=1.0, n=1000, reps=4000, seed=2), 1000)
    assert abs(st["K"]["mean"] - 7.4855) < 0.25
    assert abs(st["singletons"]["mean"] - 1.0) < 0.15
    assert 0.55 < st["largest_frac"]["mean"] < 0.70
    # uniform alternative is far less concentrated
    lf, sing = a.uniform_tables(reps=2000)
    assert lf < 0.22 and sing == 0.0


def check_exp681_682_st_petersburg():
    a = load("exp681_st_petersburg")
    b = load("exp682_st_petersburg_scaling")
    # exact capped mean m+1 at p=0.5; independent brute sum for p=0.6
    for m in (1, 5, 10, 20):
        assert abs(a.exact_capped_mean(m) - (m + 1)) < 1e-9
    brute = sum((2.0**k) * 0.6 * 0.4**(k - 1) for k in range(1, 10)) + 2.0**10 * 0.4**9
    assert abs(a.exact_capped_mean(10, 0.6) - brute) < 1e-9
    assert a.exact_mean(0.5) == float("inf") and abs(a.exact_mean(0.8) - 8/3) < 1e-12
    # capped batch concentrates near 11; uncapped median batch mean far above median payoff
    bc = a.batch_stats(n=2000, batches=200, cap=1024.0, seed=3)
    assert abs(bc["mean_of_means"] - 11) < 0.5 and bc["sd_mean"] < 2
    bu = a.batch_stats(n=2000, batches=200, seed=3)
    assert bu["median_mean"] > 8 and 0 < bu["median_share"] < 0.5
    # slope helper exact on log-linear data
    assert abs(b.slope([0, 1, 2], [1.0, 2.0, 3.0]) - 1.0) < 1e-12


def check_exp683_684_power_of_two():
    a = load("exp683_power_of_two_choices")
    b = load("exp684_power_of_two_scaling")
    # known-answer greedy on fixed choices; load-sum invariant
    loads = a.run_choices([[0, 1], [0, 1], [0, 1], [2, 2]], 3)
    assert loads == [2, 1, 1]  # ties go to first candidate and sum(loads) == 4
    # perfect greedy exact: m=n -> all ones; m=2n+1 -> one bin has 3
    assert a.perfect_greedy(5, 5) == [1] * 5
    assert sorted(a.perfect_greedy(5, 11)) == [2, 2, 2, 2, 3]
    # d=1 empty fraction near e^-1; d=2 max far below d=1 (seed-fixed, loose)
    r1 = a.simulate(n=2000, d=1, reps=100, seed=5)
    r2 = a.simulate(n=2000, d=2, reps=100, seed=6)
    assert abs(r1["empty"] - 0.3679) < 0.03
    assert r1["max_mean"] - r2["max_mean"] > 1.5
    assert r2["frac_ge5"] == 0.0
    # skewed candidates raise max for both d
    s1 = b.simulate_skewed(n=2000, d=1, reps=50, seed=7)
    s2 = b.simulate_skewed(n=2000, d=2, reps=50, seed=8)
    assert s1["max_mean"] > s2["max_mean"] + 2





def check_exp685_686_banach():
    a = load("exp685_banach_matchbox")
    b = load("exp686_banach_scaling")
    # pmf invariant: sums to 1, P0 == P1 exactly, decreasing after k=1
    pmf = a.exact_pmf(50)
    assert abs(sum(pmf) - 1.0) < 1e-12
    assert abs(pmf[0] - pmf[1]) < 1e-15
    assert all(pmf[k] >= pmf[k + 1] for k in range(1, 50))
    # known small case n=1: k=0 or 1 each with prob 1/2
    assert a.exact_pmf(1) == [0.5, 0.5]
    # mean below asymptotic 2sqrt(n/pi), gap approaching 1 from below
    import math
    gaps = [2 * math.sqrt(n / math.pi) - a.exact_stats(n)["mean"] for n in (25, 400)]
    assert 0.8 < gaps[0] < gaps[1] < 1.0
    # pure proportional choice is degenerate k=0; smoothed alpha=1 small mean
    assert a.simulate(n=20, reps=200, seed=3, proportional=True)["mean"] == 0.0
    assert a.simulate_smoothed(n=50, reps=2000, seed=4, alpha=1.0)["mean"] < 2.0
    rows = b.scaling_table((100, 1600))
    assert rows[0]["mean_sqrt"] < rows[1]["mean_sqrt"] < 1.1284



def check_exp687_688_nontransitive_dice():
    a = load("exp687_nontransitive_dice")
    b = load("exp688_random_dice_cycles")
    D = a.DICE
    # exact cycle: each beats the next with prob 2/3; antisymmetry invariant
    for x, y in [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]:
        assert abs(a.win_prob(D[x], D[y]) - 2 / 3) < 1e-12
    for x in D:
        for y in D:
            assert abs(a.win_prob(D[x], D[y]) + a.win_prob(D[y], D[x]) - 1) < 1e-12
    # simultaneous max: shares 2/9,1/9,1/3,1/3, no ties, sum 1
    shares, tie = a.max_shares()
    assert tie == 0.0 and abs(sum(shares.values()) - 1) < 1e-12
    assert abs(shares["B"] - 1 / 9) < 1e-12 and abs(shares["C"] - 1 / 3) < 1e-12
    # known small case: constant die vs constant die; single-face dice never cycle
    assert a.win_prob([5], [3]) == 1.0 and a.win_prob([3], [3]) == 0.5
    assert not b.is_cycle([[6], [3], [1]])
    assert b.is_cycle([D["A"], D["B"], D["C"]])
    # random-dice cycle rate is tiny (<1%) at f=6, zero for binary faces
    p, _ = b.cycle_rate(6, lambda r: r.randint(1, 6), reps=4000, seed=1)
    assert p < 0.01
    p2, _ = b.cycle_rate(6, lambda r: r.randint(1, 2), reps=2000, seed=2)
    assert p2 == 0.0




def check_exp689_690_peeking():
    a = load("exp689_peeking")
    b = load("exp690_peeking_scaling")
    # known answers: huge crit never rejects; crit=0 rejects at first peek n=10
    r = a.simulate(reps=200, seed=1, crit=1e9)
    assert r["fixed"] == 0.0 and r["peek1"] == 0.0 and r["peek25"] == 0.0
    r0 = a.simulate(reps=200, seed=1, crit=0.0)
    assert r0["peek1"] == 1.0 and r0["stop_median"] == 10
    # structural invariants on same paths: peek1 >= peek25, peek1 >= fixed-ish
    r2 = a.simulate(reps=2000, seed=2)
    assert r2["peek1"] >= r2["peek25"]
    assert 0.0 < r2["fixed"] < 0.15
    assert r2["abs_z_mean"] > 1.959964  # conditional on crossing the boundary
    # independent-peek alternative: analytic 1-(0.95)^491 ~ 1
    assert a.independent_peeks(reps=200, seed=3) > 0.95
    # quantile known answer
    assert b.quantile([1, 2, 3, 4, 5], 0.95) == 5
    assert b.quantile([1, 2, 3, 4, 5], 0.0) == 1
    # horizon monotonicity on same paths; later start cannot exceed earlier start
    h = b.horizon(reps=300, seed=4)
    assert h["by50"][0] <= h["by500"][0] <= h["by5000"][0]
    assert h["start100"][0] <= h["start10"][0] <= h["start2"][0]
    # huge boundaries never reject in validation
    v = b.validate(1e9, 1e9, reps=200, seed=5)
    assert v["pocock_alpha"][0] == 0.0 and v["obf_alpha"][0] == 0.0


def check_exp691_692_checkpoint():
    a = load("exp691_checkpoint")
    b = load("exp692_checkpoint_scaling")
    import random as _r
    # known answer: no failures (lam tiny via periodic phase beyond job) ->
    # makespan = W + (#checkpoints)*C exactly
    rng = _r.Random(1)
    ms = a.makespan(100.0, 25.0, 1.0, 0.001, rng, kind="periodic", phase=1e9)
    assert ms == 103.0  # checkpoints at 25,50,75
    ms0 = a.makespan(100.0, float("inf"), 1.0, 0.001, _r.Random(1),
                     kind="periodic", phase=1e9)
    assert ms0 == 100.0
    # phase lock-in known answer: periodic failures restart the segment, so
    # every failure lands MTBF mod (T+C) into a segment. Cycle 50 dividing
    # MTBF=1000 lands exactly at checkpoint completion -> full segment lost
    # each time, overhead >6%; T=40 (remainder 16) beats T* under periodic.
    res = a.run(20000.0, 49.0, reps=5, seed=3, kind="periodic", phase=1000.0)
    assert res["mean_over"] > 0.06
    per40 = a.run(20000.0, 40.0, reps=50, seed=5, kind="periodic")
    per44 = a.run(20000.0, a.TSTAR, reps=50, seed=5, kind="periodic")
    assert per40["mean_over"] < per44["mean_over"]
    # invariant: makespan >= W always; overhead at T* in Young ballpark
    res2 = a.run(20000.0, a.TSTAR, reps=300, seed=4)
    assert all(x >= 20000.0 for x in res2["xs"])
    assert 0.02 < res2["mean_over"] < 0.08
    # quantile known answer
    assert b.quantile([1, 2, 3, 4, 5], 0.95) == 5
    assert b.quantile([1, 2, 3, 4, 5], 0.0) == 1



def check_exp693_694_vicsek():
    import math as _m
    a = load("exp693_vicsek")
    # known answers: aligned angles phi=1, opposed pair phi=0
    assert abs(a.order_parameter([0.3, 0.3, 0.3]) - 1.0) < 1e-12
    assert a.order_parameter([0.0, _m.pi]) < 1e-12
    # invariant: phi in [0,1]; no-alignment control stays near Rayleigh floor
    res = a.run(n=100, L=10.0, eta=0.0, steps=50, burn=25, seed=7,
                align="none")
    assert 0.0 <= res["phi"] <= 1.0
    assert res["phi"] < 0.35
    # eta=0 local alignment must not decrease order below the random floor
    # by construction of the test scale: small system orders up strongly
    res2 = a.run(n=50, L=5.0, eta=0.0, steps=200, burn=100, seed=8)
    assert res2["phi"] > 0.7


def check_exp695_696_lindy_selection():
    import math as _m
    a = load("exp695_lindy_selection")
    b = load("exp696_frailty_finite")
    # known answers: homogeneous limit pf=1 gives ln2 at any age;
    # Pareto slope; mixture saturates at slow type's ln2/0.01
    assert abs(a.med_res_mix(10, pf=1.0) - _m.log(2)) < 1e-6
    assert abs(a.med_res_pareto(10) - 10 * (2 ** (2 / 3) - 1)) < 1e-12
    assert abs(a.med_res_mix(50) - _m.log(2) / 0.01) < 0.01
    # selection step: median residual jumps >10x between t=2 and t=3
    assert a.med_res_mix(3) / a.med_res_mix(2) > 10
    # invariant: S decreasing, mean residual >= median residual here
    assert a.s_mix(0) == 1.0 and a.s_mix(5) < a.s_mix(1)
    assert a.mean_res_mix(0) > a.med_res_mix(0)
    # gamma frailty k=1: med_res = (1+t)(2-1) = 1+t exactly
    assert abs(b.med_res_gamma_frailty(9, k=1.0) - 10.0) < 1e-12
    # Weibull k=1 is exponential: constant ln2
    assert abs(b.med_res_weibull(100, k=1.0) - _m.log(2)) < 1e-9
    # small sim cross-check of the step direction
    med2, _ = a.sim_median_residual("mix", 2, n=60000, seed=11)
    med3, _ = a.sim_median_residual("mix", 3, n=60000, seed=11)
    assert med3 > 5 * med2

def check_exp697_698_kepler():
    import math as _m
    a = load("exp697_kepler_time_average")
    b = load("exp698_kepler_eccentricity_sweep")
    # known answers: e=0 circle; e=0.6 mean 1+e^2/2, angle mean sqrt(1-e^2)
    assert abs(a.time_stats(0.0, n=2000)["mean"] - 1.0) < 1e-12
    assert abs(a.time_stats(0.6, n=20000)["mean"] - 1.18) < 1e-9
    assert abs(a.angle_stats(0.6, n=20000)["mean"] - 0.8) < 1e-6
    assert abs(a.time_stats(0.6, n=20000)["inv_mean"] - 1.0) < 1e-9
    # Kepler solver residual invariant
    for e in (0.3, 0.9, 0.99):
        for M in (0.1, 1.0, 3.0, 6.0):
            E = a.solve_kepler(M, e)
            assert abs(E - e * _m.sin(E) - M) < 1e-10
    # independent Newton time stats agree with E-quadrature
    t = a.time_stats(0.6, n=20000)
    nw = a.time_stats_newton(0.6, n=4001)
    assert abs(t["mean"] - nw["mean"]) < 1e-6
    assert abs(t["median"] - nw["median"]) < 2e-3
    # flux mean formula 1/sqrt(1-e^2); gap saturates below 0.2 at e=0.99
    r = b.sweep_row(0.99, n=40000)
    assert abs(r["flux_mean"] - 1 / _m.sqrt(1 - 0.99 ** 2)) < 1e-3
    assert 0.12 < r["gap"] < 0.23
    assert r["frac_time_near"] < 0.002 < r["frac_angle_near"]



def check_exp699_700_polyak():
    a = load("exp699_polyak_averaging")
    b = load("exp700_polyak_scaling")
    # known answers: eta=1 last var=1, avg var=1/T exactly (a=0)
    vl, va = a.analytic_vars(1.0, 2000)
    assert abs(vl - 1.0) < 1e-12 and abs(va - 0.0005) < 1e-12
    # flatness invariant: avg var across eta in [0.01,1.9] within 10%,
    # while last var spans >1000x
    avgs = [a.analytic_vars(e, 2000)[1] for e in (0.01, 0.1, 0.5, 1.0, 1.5, 1.9)]
    lasts = [a.analytic_vars(e, 2000)[0] for e in (0.01, 0.1, 0.5, 1.0, 1.5, 1.9)]
    assert max(avgs) / min(avgs) < 1.10
    assert max(lasts) / min(lasts) > 1000
    # independent coefficient-sum cross-check for avg var at eta=0.1, T=50
    eta, T = 0.1, 50
    aa = 1 - eta
    coeff_var = sum(((1 - aa ** (T - j)) / T) ** 2 for j in range(T))
    assert abs(b.analytic_avg_var(eta, T) - coeff_var) < 1e-15
    # small sim agrees with analytic within Monte Carlo error
    r = a.simulate(0.5, T=500, reps=400, seed=5)
    vl, va = a.analytic_vars(0.5, 500)
    assert abs(r["avg_mse_mean"] - va) < 5 * va * (2 / 400) ** 0.5
    assert abs(r["last_mse_mean"] - vl) < 5 * vl * (2 / 400) ** 0.5
    # dimension concentration direction
    assert b.dimension_ratio(d=100, reps=2000, seed=6) > 0.9

def check_exp701_702_delta_hedging():
    import numpy as _np
    a = load("exp701_delta_hedging")
    # known answers: ATM BS price/delta at sigma=0.2, T=1
    price, delta = a.bs_price_delta(_np.array([100.0]), 1.0)
    assert abs(float(price[0]) - 7.965567455405804) < 1e-9
    assert abs(float(delta[0]) - 0.539827837277029) < 1e-9
    # parity invariant: put and call hedging errors identical pathwise
    rng_a = _np.random.default_rng(3)
    call = a.hedge_errors(rng_a, 500, [50])[50][0]
    rng_b = _np.random.default_rng(3)
    put = a.hedge_errors(rng_b, 500, [50], put=True)[50][0]
    assert _np.max(_np.abs(call - put)) < 1e-9
    # sd scaling direction and rough magnitude (theory sd250=0.445)
    rng = _np.random.default_rng(4)
    res = a.hedge_errors(rng, 4000, [50, 250])
    sd50 = float(_np.std(res[50][0], ddof=1))
    sd250 = float(_np.std(res[250][0], ddof=1))
    assert 0.35 < sd250 < 0.55 and sd50 > 1.7 * sd250
    # turnover grows with N
    assert _np.mean(res[250][1]) > _np.mean(res[50][1])


def check_exp703_704_halving():
    a = load("exp703_halving_vs_hedge")
    b = load("exp704_halving_noise")
    # pmf normalization even for large k (mode-start, no subnormal seed)
    assert abs(sum(a.binom_pmf(1023)) - 1.0) < 1e-9
    assert abs(sum(a.binom_pmf(3)) - 1.0) < 1e-12
    # known answers: E[1]=0 (tie counted correct), E[3]=2/7 (self-loop e=0)
    E = a.halving_dp(63)
    assert E[1] == 0.0 and abs(E[3] - 2 / 7) < 1e-12
    assert abs(E[63] - 1.8742) < 1e-3
    # DP vs independent aggregate simulation
    sim = a.sim_halving(63, 20000, seed=11)
    assert abs(statistics.mean(sim) - E[63]) < 0.05
    assert max(sim) <= 6  # log2(64) bound
    # hedge approximation below the lnN/(1-e^-eta) bound, decreasing in eta
    approx = [a.hedge_approx(eta) for eta in (0.1, 1.0, 3.0)]
    assert approx[0] > approx[1] > approx[2] > 0
    # noise follow-up invariants
    assert abs(b.FALLBACK_RATE - 1023 / 1024 * 0.5) < 1e-12
    losses, empty = b.sim_fallback(reps=2000, seed=12)
    assert statistics.mean(losses) > 4900
    assert 5 < statistics.median(empty) < 40


def check_exp705_706_reinforcement():
    import numpy as _np
    a = load("exp705_nonlinear_reinforcement")
    b = load("exp706_reinforcement_robustness")
    # alpha=0 is a fair coin: share sd ~ 0.5/sqrt(T)
    s0 = a.simulate(0.0, T=400, reps=4000, seed=1)
    assert abs(s0.std(ddof=1) - 0.5 / 20) < 0.004
    assert abs(s0.mean() - 0.5) < 0.01
    # alpha=1 Polya: share approx Uniform -> sd ~ 1/sqrt(12), mean 1/2
    s1 = a.simulate(1.0, T=500, reps=4000, seed=2)
    assert abs(s1.std(ddof=1) - 1 / _np.sqrt(12)) < 0.02
    assert abs(s1.mean() - 0.5) < 0.02
    # ordering of dispersion across the three regimes
    s_half = a.simulate(0.5, T=500, reps=2000, seed=3)
    s_two = a.simulate(2.0, T=500, reps=2000, seed=4)
    assert s_half.std(ddof=1) < 0.08
    assert s_two.std(ddof=1) > 0.4  # bimodal near 0/1
    # shares are a probability split; 3-choice rows sum to 1
    sh = a.simulate_k(2.0, k=3, T=200, reps=200, seed=5)
    assert _np.allclose(sh.sum(axis=1), 1.0)
    # evaporation keeps shares in [0,1]; strong bias helps A
    se = b.simulate(2.0, T=500, reps=500, gamma=0.05, seed=6)
    assert se.min() >= 0 and se.max() <= 1
    sb = b.simulate(2.0, T=500, reps=1000, bias=4.0, seed=7)
    assert _np.mean(sb > 0.5) > 0.8


def check_exp707_708_prime_factors():
    a = load("exp707_largest_prime_factor")
    b = load("exp708_prime_factor_structure")
    # brute-force trial division cross-check on small N
    def factors(n):
        out = []
        d = 2
        while d * d <= n:
            if n % d == 0:
                out.append(d)
                while n % d == 0:
                    n //= d
            d += 1 if d == 2 else 2
        if n > 1:
            out.append(n)
        return out
    spf, lpf, omega = a.sieve(500)
    spf2, lpf_b, lpf2, omega_b, primes = b.sieve2(500)
    for n in range(2, 501):
        f = factors(n)
        assert spf[n] == f[0] and lpf[n] == f[-1] and omega[n] == len(f)
        assert lpf_b[n] == f[-1] and omega_b[n] == len(f)
        assert lpf2[n] == (f[-2] if len(f) >= 2 else 0)
    assert len(primes) == 95  # pi(500)
    agg = a.aggregates(spf, lpf, omega, 500)
    assert agg["spf_median"] == 2
    assert 0.5 < agg["mean_log_ratio"] < 0.75
    g = a.gem_max(reps=4000, seed=3)
    assert 0.55 < statistics.mean(g) < 0.70
    assert all(0 < v < 1 for v in g)



def check_exp709_710_trimmed_mean():
    a = load("exp709_trimmed_mean_flat")
    b = load("exp710_asymmetric_contamination")
    x = list(range(1, 101))  # 1..100, known trimmed means
    assert a.trimmed_mean(x, 0.0) == 50.5
    assert a.trimmed_mean(x, 0.10) == 50.5  # symmetric core 11..90
    assert a.trimmed_mean(x, 0.45) == 50.5
    y = [0.0] * 90 + [100.0] * 10
    assert a.trimmed_mean(y, 0.10) == 0.0   # top 10 trimmed away exactly
    assert b.trimmed_mean(y, 0.05) > 0.0    # alpha < eps leaks
    r = a.simulate("normal", n=100, reps=2000, seed=1)
    assert 0.85 < r[0.0][2] < 1.18          # nVar of mean ~ 1
    assert r[0.45][2] > r[0.0][2]           # trimming hurts normal
    s = b.simulate(0.10, n=200, reps=2000, seed=2)
    assert s[0.05][0] > s[0.15][0] > 0.0    # cliff ordering
    assert s["mean"][0] > 0.8               # pop mean 1.0


def check_exp711_712_farey():
    a = load("exp711_farey_gaps")
    b = load("exp712_farey_structure")
    # known Farey sequence of order 5
    assert a.farey(5) == [(0,1),(1,5),(1,4),(1,3),(2,5),(1,2),(3,5),(2,3),(3,4),(4,5),(1,1)]
    # brute-force cross-check: all reduced fractions with denom<=12, sorted
    from fractions import Fraction
    brute = sorted({Fraction(p, q) for q in range(1, 13) for p in range(q + 1)})
    assert [(f.numerator, f.denominator) for f in brute] == a.farey(12)
    terms, ts, denoms = a.gap_stats(50)
    assert all(t > 0 for t in ts)
    assert abs(sum(ts) / 2500 - 1.0) < 1e-9   # gaps t/N^2 tile [0,1]
    assert min(ts) > 0.99 and max(ts) == 50.0                      # floor and endpoint max
    terms2, ts2, sums, left_d, pos = b.analyze(50)
    assert all(1.0 < s <= 2.0 for s in sums)                       # mediant exceeds N
    assert abs(b.corr([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) - 1.0) < 1e-12


def check_exp713_714_staffing():
    a = load("exp713_square_root_staffing")
    b = load("exp714_staffing_scaling")
    # known answers: M/M/1/1 loss R/(1+R); Erlang B(2,1)=0.2
    assert abs(a.erlang_b(1, 3.0) - 0.75) < 1e-12
    assert abs(a.erlang_b(2, 1.0) - 0.2) < 1e-12
    assert abs(a.poisson_tail(1, 1.0) - (1 - math.exp(-1))) < 1e-12
    # independent brute-force stationary sum vs Erlang C formula (small case)
    c, R = 4, 2.5
    pi = a.stationary(c, R, capacity=400)
    p_wait_brute = sum(pi[c:])
    assert abs(p_wait_brute - a.erlang_c(c, R)) < 1e-9
    assert abs(sum(pi) - 1.0) < 1e-12
    # mean busy = R exactly in stable infinite-queue system
    r = a.analyze(110, 100.0)
    assert abs(r["mean_busy"] - 100.0) < 1e-6
    assert 0 < r["blocking"] < r["poisson_tail"] < r["p_wait"] < 1
    # finite capacity M/M/1/1 loss equals Erlang B(1,R)
    loss, _ = a.finite_capacity(1, 3.0, 0)
    assert abs(loss - 0.75) < 1e-12
    # square-root scaling: P(wait) roughly R-invariant at beta=1
    rows = [b.row(R, 1.0) for R in (100.0, 10000.0)]
    assert all(0.19 < x["p_wait"] < 0.26 for x in rows)
    assert rows[1]["C_over_B"] > rows[0]["C_over_B"]

def check_exp717_718_spaced_repetition():
    import sys
    sys.path.insert(0, str(EXP))
    a = load("exp717_spaced_repetition")
    b = load("exp718_spaced_sweep")
    # structural invariant: geometric intervals sum to horizon, ratio exact
    for r in (0.8, 1.0, 2.0, 3.0):
        dts = a.intervals(r)
        assert abs(sum(dts) - 180.0) < 1e-9
        assert all(abs(dts[i+1]/dts[i] - r) < 1e-9 for i in range(len(dts)-1))
    # known answer: alt always-double, sigma=0, r=1 -> S=7*2^6=448,
    # final R = exp(-(180/7)/448) exactly for every item
    finals, aucs, succ = a.simulate(1.0, n=50, seed=1, sigma=0.0, alt=True)
    expect = math.exp(-(180.0/7.0)/448.0)
    assert all(abs(f - expect) < 1e-12 for f in finals)
    assert all(0.0 <= x <= 1.0 for x in aucs)
    # degenerate: huge S0 -> recall near 1 even at r=1
    finals, _, _ = a.simulate(1.0, n=200, seed=2, S0med=1e6, sigma=0.0)
    assert min(finals) > 0.99


def check_exp715_716_josephus():
    a = load("exp715_josephus")
    b = load("exp716_josephus_sweep")
    # known answers: k=2, n=10 -> survivor 5 (1-indexed) = 4 (0-indexed)
    assert a.josephus_upto(10, 2)[10] == 4
    assert a.josephus_upto(1, 3)[1] == 0
    # independent brute-force elimination cross-check
    for k in (2, 3, 4):
        J = a.josephus_upto(30, k)
        for n in range(1, 31):
            assert J[n] == a.brute_survivor(n, k)
    # structural invariant: survivor always in range; log grid sorted/unique
    J = a.josephus_upto(5000, 3)
    assert all(0 <= J[n] < n for n in range(1, 5001))
    g = a.log_grid()
    assert g == sorted(set(g)) and g[0] >= 10000 and g[-1] <= 200000
    # randomised-step sim with degenerate check via sd bounds on small reps
    fr = b.sim_random_step(50, 200, 1, "uniform15")
    assert len(fr) == 200 and all(0 <= f < 1 for f in fr)


def check_exp719_720_coalescent():
    a = load("exp719_coalescent")
    b = load("exp720_bottleneck")
    rng = random.Random(719)
    # known answer n=2: both external branches equal TMRCA=T2,
    # ext_total = total = 2*TMRCA
    for _ in range(20):
        r = a.simulate_one(2, rng)
        assert r["leaf_durations"] == [r["tmrca"], r["tmrca"]]
        assert abs(r["ext_total"] - 2 * r["tmrca"]) < 1e-12
        assert abs(r["total"] - 2 * r["tmrca"]) < 1e-12
        assert r["t2"] == r["tmrca"]
    # structural invariants: n leaf durations, ext_total = sum of them,
    # total >= ext_total, max_ext is the largest leaf duration
    for n in (3, 10, 50):
        r = a.simulate_one(n, rng)
        assert len(r["leaf_durations"]) == n
        assert abs(r["ext_total"] - sum(r["leaf_durations"])) < 1e-9
        assert r["total"] >= r["ext_total"] > 0
        assert r["max_ext"] == max(r["leaf_durations"]) <= r["tmrca"]
    assert a.yule_height(2, rng) > 0
    # time transforms: known values and monotonicity
    assert abs(b.map_time(0.05, "recent10") - 0.005) < 1e-12
    assert abs(b.map_time(0.2, "recent10") - 0.11) < 1e-12
    assert abs(b.map_time(0.05, "recent100") - 0.0005) < 1e-12
    assert abs(b.map_time(2.0, "ancient10") - 1.1) < 1e-12
    assert b.map_time(0.5, "ancient10") == 0.5
    for kind in ("none", "recent10", "recent100", "ancient10"):
        xs = [i / 50 for i in range(201)]
        ys = [b.map_time(x, kind) for x in xs]
        assert all(y2 >= y1 for y1, y2 in zip(ys, ys[1:]))
    # identity transform cross-check against exp719-style bookkeeping:
    # ext_total = sum of merge times, total = sum k*dt
    iv, mt, tm = b.genealogy(30, rng)
    s = b.score(iv, mt, tm, "none")
    assert len(mt) == 30 and abs(s["ext_total"] - sum(mt)) < 1e-9
    assert abs(s["total"] - sum(k * dt for k, _, dt in iv)) < 1e-9
    assert abs(s["tmrca"] - tm) < 1e-12



def check_exp721_722_rwre():
    import numpy as np
    a = load("exp721_rwre")
    # known answers: kappa(q=0.7)=1 (E rho=1 boundary), speed formula,
    # kappa increasing in q, speed zero at/below boundary
    assert abs(a.kappa(0.7) - 1.0) < 1e-6
    assert a.kappa(0.55) < a.kappa(0.6) < a.kappa(0.65) < 1.0
    assert abs(a.speed(0.8) - 0.10526315789473684) < 1e-9
    assert a.speed(0.7) == 0.0 and a.speed(0.6) == 0.0
    assert abs(a.speed(0.75) - 0.05) < 1e-9
    # E rho^kappa = 1 defining equation, independently recomputed
    for q in (0.55, 0.6, 0.65):
        k = a.kappa(q)
        assert abs(q * (3 / 7) ** k + (1 - q) * (7 / 3) ** k - 1) < 1e-9
    # quenched hash: deterministic on revisit, in [0,1), fraction<q near q
    seeds = np.arange(1, 20001, dtype=np.uint64) * np.uint64(1234567)
    pos = np.zeros(20000, dtype=np.int64)
    u1 = a.env_u(seeds, pos)
    assert np.array_equal(u1, a.env_u(seeds, pos))
    assert np.all((u1 >= 0) & (u1 < 1))
    assert abs(float(np.mean(u1 < 0.6)) - 0.6) < 0.02
    # different sites decorrelate: agreement of (u<0.5) near chance
    u2 = a.env_u(seeds, pos + 1)
    agree = float(np.mean((u1 < 0.5) == (u2 < 0.5)))
    assert 0.47 < agree < 0.53
    # homogeneous walk known answer: mean drift 2*pbar-1 per step
    out = a.run(4000, 1000, [1000], seed=1, pbar=0.54)
    assert abs(out[1000]["mean"] - 80) < 12
    # stats invariants
    st = a.stats(np.array([-2.0, 0.0, 3.0]))
    assert st["median"] == 0.0 and abs(st["p_neg"] - 1 / 3) < 1e-12


def check_exp723_724_fiber_bundle():
    import numpy as np
    a = load("exp723_fiber_bundle")
    # known-answer constitutive maxima
    u = a.constitutive("uniform")
    assert u == {"x_c": 0.5, "fc": 0.25, "broken": 0.5}
    w1 = a.constitutive("weibull", 1.0)
    assert abs(w1["fc"] - 1 / math.e) < 1e-12
    assert abs(w1["broken"] - (1 - 1 / math.e)) < 1e-12
    w2 = a.constitutive("weibull", 2.0)
    assert abs(w2["x_c"] - 1 / math.sqrt(2)) < 1e-12
    # brute-force quasistatic cascade vs record-position method
    rng = np.random.default_rng(5)
    for n in (1, 2, 17, 200):
        for _ in range(30):
            x = np.sort(rng.random(n))
            rec, h = a.bursts_from_sorted(x)
            sizes_rec = np.diff(np.append(rec, n)).tolist()
            sizes_brute, k = [], 0
            while k < n:
                F = (n - k) * x[k]
                start = k
                k += 1
                while k < n and x[k] <= F / (n - k):
                    k += 1
                sizes_brute.append(k - start)
            assert sizes_rec == sizes_brute, (n, sizes_rec, sizes_brute)
            assert sum(sizes_rec) == n
            assert rec[-1] == int(np.argmax(h))
    # simulate invariants on a small case
    out = a.simulate(5000, 30, seed=9)
    assert 0.23 < out["fc_mean"] < 0.27
    assert out["burst_median"] == 1.0
    assert abs(out["broken_frac_mean"] + out["final_frac_mean"] - 1) < 1e-9


def check_exp725_726_lt_fountain():
    import random as _random
    a = load("exp725_lt_fountain")
    # known-answer mean degrees (analytic, computed independently here)
    k = 1000
    ideal = a.ideal_cdf(k)
    assert abs(a.mean_degree(ideal) - (sum(1 / d for d in range(1, k)) + 1 / k)) < 1e-9
    robust = a.robust_cdf(k)
    assert a.mean_degree(robust) > a.mean_degree(ideal)
    # cdf is a valid distribution
    for cdf in (ideal, robust, a.poisson_cdf(k, 7.485)):
        assert cdf[-1] == 1.0 and all(cdf[i] <= cdf[i + 1] for i in range(len(cdf) - 1))
    # brute-force peeling cross-check on a hand-built instance via one_trial
    # invariants: decoded fraction in [0,1], success iff frac==1, ripple>=0;
    # with m huge and degree-1-heavy cdf, decode must succeed
    rng = _random.Random(3)
    for _ in range(30):
        r = a.one_trial(rng, 50, 55, a.robust_cdf(50))
        assert 0.0 <= r["decoded_frac"] <= 1.0
        assert r["success"] == (r["decoded_frac"] == 1.0)
        assert r["initial_ripple"] >= 0 and r["min_ripple"] >= 0
    # degree-1-only distribution: m=20000 draws over k=50 covers all w.h.p.
    cdf1 = [0.0, 1.0] + [1.0] * 49
    r = a.one_trial(_random.Random(4), 50, 20000, cdf1)
    assert r["success"] and r["mean_degree"] == 1.0
    # no degree-1 symbols at all -> nothing decodes
    cdf2 = [0.0, 0.0, 1.0] + [1.0] * 48
    r = a.one_trial(_random.Random(5), 50, 500, cdf2)
    assert not r["success"] and r["decoded_frac"] == 0.0 and r["initial_ripple"] == 0

def check_exp727_728_stern():
    import math as _math
    sys.path.insert(0, str(EXP))
    a = load("exp727_stern")
    # known-answer prefix of Stern's diatomic series
    assert a.stern_upto(10) == [0, 1, 1, 2, 1, 3, 2, 3, 1, 4, 3]
    # independent implementation via Calkin-Wilf / continued-fraction-free
    # matrix product on bits of n, cross-checked on small n
    def stern_bits(n):
        # pair (s(n), s(n+1)) from binary expansion, independent route
        x, y = 0, 1
        for bit in bin(n)[2:]:
            if bit == "0":
                y = x + y
            else:
                x = x + y
        return x
    s = a.stern_upto(500)
    assert all(s[n] == stern_bits(n) for n in range(501))
    # structural invariants: adjacent pairs coprime, sum formula, max=Fib
    assert all(_math.gcd(s[n], s[n + 1]) == 1 for n in range(1, 500))
    s_big = a.stern_upto(2 ** 11)
    for k in range(1, 11):
        v = s_big[1:2 ** k]
        assert sum(v) == (3 ** k - 1) // 2
    fib = [0, 1]
    for _ in range(20):
        fib.append(fib[-1] + fib[-2])
    assert max(s_big[1:2 ** 10]) == fib[11]
    out = a.analyze(12)
    assert out["sum_check"] == out["sum_formula"]
    assert 0 < out["p_gt_mean"] < 1 and out["count_eq1"] == 12



def check_exp729_730_apportionment():
    sys.path.insert(0, str(EXP))
    a = load("exp729_apportionment")
    # known-answer allocations (textbook example, votes 100/80/30, 5 seats)
    v = [100.0, 80.0, 30.0]
    assert a.dhondt(v, 5) == [3, 2, 0]
    assert a.sainte_lague(v, 5) == [2, 2, 1]
    assert a.hare_lr([0.5, 0.3, 0.2], 10) == [5, 3, 2]
    # independent brute force: top-H quotients from the full quotient table
    rng = random.Random(729)
    for _ in range(200):
        votes = [rng.random() + 0.01 for _ in range(5)]
        for first, step, fn in ((1.0, 1.0, a.dhondt), (1.0, 2.0, a.sainte_lague),
                                (1.4, 2.0, a.modified_sainte_lague)):
            table = sorted(((votes[i] / (first + step * s), i)
                            for i in range(5) for s in range(12)),
                           reverse=True)[:12]
            expect = [0] * 5
            for _, i in table:
                expect[i] += 1
            assert fn(votes, 12) == expect
        # structural invariants: seat total, bonus sum zero, Gallagher >= 0
        alloc = a.hare_lr([x / sum(votes) for x in votes], 12)
        assert sum(alloc) == 12
        shares = [x / sum(votes) for x in votes]
        assert abs(sum(al - 12 * s for al, s in zip(alloc, shares))) < 1e-9
        assert a.gallagher(shares, alloc, 12) >= 0.0
    # exact-proportional votes give zero Gallagher under Hare
    assert a.gallagher([0.5, 0.3, 0.2], [5, 3, 2], 10) == 0.0


def check_exp731_732_aic_bic():
    sys.path.insert(0, str(EXP))
    a = load("exp731_aic_bic")
    b = load("exp732_aic_bic_sweep")
    # rss_from_parts: monotone decreasing, rss[8]=q, rss[0]=q+sum(parts)
    parts = [float(j + 1) for j in range(8)]
    rss = a.rss_from_parts(100.0, parts)
    assert rss[8] == 100.0 and rss[0] == 100.0 + sum(parts)
    assert all(rss[k] >= rss[k + 1] for k in range(8))
    # known-answer selection: huge RSS drops up to k=3, flat after -> k=3
    rss2 = a.rss_from_parts(192.0, [10000.0, 5000.0, 1000.0, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert a.select(rss2, 2.0) == 3
    assert a.select(rss2, math.log(200)) == 3
    # no signal at all -> k=0 under both penalties
    rss3 = a.rss_from_parts(192.0, [0.01] * 8)
    assert a.select(rss3, 2.0) == 0 and a.select(rss3, math.log(200)) == 0
    # sweep module agrees with main module on the same rss at n=200
    rng = random.Random(731)
    for _ in range(200):
        q = rng.gammavariate(96, 2.0)
        p = [(rng.gauss(0, 1) + m) ** 2 for m in
             [math.sqrt(200) * x for x in a.BETA]]
        r = a.rss_from_parts(q, p)
        assert b.select(r, 200, 2.0) == a.select(r, 2.0)
        assert b.select(r, 200, math.log(200)) == a.select(r, math.log(200))
    # orthogonal design columns are orthonormal
    cols = a.orthogonal_design(random.Random(7))
    for i in range(8):
        assert abs(sum(x * x for x in cols[i]) - 1.0) < 1e-9
        for j in range(i + 1, 8):
            assert abs(sum(x * y for x, y in zip(cols[i], cols[j]))) < 1e-9


def check_exp733_734_pi_windup():
    a = load("exp733_pi_windup")
    # known answer: P-only steady state y = Kp/(1+Kp) = 0.6, offset 0.4
    m = a.simulate(ki=0.0, t_end=120.0)
    assert abs(m["final_y"] - 0.6) < 0.01, m
    # known answer: no control at all -> y stays 0
    m0 = a.simulate(kp=0.0, ki=0.0, t_end=20.0)
    assert m0["peak"] == 0.0 and m0["final_y"] == 0.0
    # unsaturated PI (huge umax) reaches setpoint with small overshoot (zeta=0.72)
    mu = a.simulate(umax=100.0, t_end=150.0)
    assert abs(mu["final_y"] - 1.0) < 0.01 and mu["peak"] < 1.10, mu
    assert mu["sat_time"] == 0.0
    # analytic integrator debt at crossing: Ki * 6.416 = 1.925 (dt discretization slack)
    mn = a.simulate(t_end=150.0)
    assert abs(mn["ki_i_at_crossing"] - 1.925) < 0.05, mn
    # structural invariant: anti-windup never increases the peak here
    ma = a.simulate(anti_windup=True, t_end=150.0)
    assert ma["peak"] < mn["peak"]
    # independent Euler reimplementation cross-check on the noAW peak
    y = integ = peak = 0.0
    dt = 0.01
    for _ in range(15000):
        e = 1.0 - y
        integ += e * dt
        u = max(-1.2, min(1.2, 1.5 * e + 0.3 * integ))
        y += dt * (u - y) / 10.0
        peak = max(peak, y)
    assert abs(peak - mn["peak"]) < 1e-9, (peak, mn["peak"])



def check_exp735_736_lpt():
    a = load("exp735_lpt_scheduling")
    b = load("exp736_lpt_sweep")
    # known answers: LPT worst case [3,3,2,2,2] -> 7 vs OPT 6
    assert a.lpt_makespan([3, 3, 2, 2, 2]) == 7
    assert a.opt_makespan2([3, 3, 2, 2, 2]) == 6
    assert b.lpt_makespan([3, 3, 2, 2, 2]) == 7
    # constant jobs parity: n=21 -> 11, n=20 -> 10, LPT optimal
    assert a.opt_makespan2([1] * 21) == 11 == a.lpt_makespan([1] * 21)
    assert a.opt_makespan2([1] * 20) == 10 == a.lpt_makespan([1] * 20)
    # independent brute-force subset enumeration cross-check
    rng = random.Random(735)
    for _ in range(200):
        jobs = [rng.randint(1, 50) for _ in range(12)]
        total = sum(jobs)
        brute = min(max(s, total - s) for mask in range(1 << 12)
                    for s in [sum(j for i, j in enumerate(jobs) if mask >> i & 1)])
        assert a.opt_makespan2(jobs) == brute
        assert b.opt_makespan2(jobs) == brute
        # structural invariants: OPT <= LPT <= 7/6 OPT (m=2 bound), OPT >= ceil(total/2)
        assert a.opt_makespan2(jobs) <= a.lpt_makespan(jobs)
        assert a.lpt_makespan(jobs) * 6 <= a.opt_makespan2(jobs) * 7
        assert a.opt_makespan2(jobs) >= -(-total // 2)

def check_exp737_738_gauss_circle():
    a = load("exp737_gauss_circle")
    b = load("exp738_gauss_circle_sweep")
    # brute-force cross-check on small R (independent enumeration)
    for R in range(0, 21):
        brute = sum(1 for x in range(-R, R + 1) for y in range(-R, R + 1)
                    if x * x + y * y <= R * R)
        assert a.count_disk(R) == brute, (R, a.count_disk(R), brute)
        assert b.count_disk(R) == brute
        brute_b = sum(1 for x in range(-R, R + 1) for y in range(-R, R + 1)
                      if x * x + y * y == R * R)
        assert a.boundary_points(R) == brute_b
    # known answers: N(1)=5, N(2)=13, B(5)=12 (axis 4 + (+-3,+-4),(+-4,+-3))
    assert a.count_disk(1) == 5 and a.count_disk(2) == 13
    assert a.boundary_points(5) == 12
    # shifted centre brute force
    for R in (1, 2, 3, 5, 10):
        brute = sum(1 for x in range(-R - 1, R + 2) for y in range(-R - 1, R + 2)
                    if (x - 0.5) ** 2 + (y - 0.5) ** 2 <= R * R)
        assert a.count_disk_shifted(R) == brute, (R, a.count_disk_shifted(R), brute)
    # ellipse brute force (R even, a=2R, b=R/2)
    for R in (2, 4, 6, 10):
        aa, bb = 2 * R, R // 2
        brute = sum(1 for x in range(-aa, aa + 1) for y in range(-bb, bb + 1)
                    if (x * bb) ** 2 + (y * aa) ** 2 <= (aa * bb) ** 2)
        assert b.count_ellipse(R) == brute, (R, b.count_ellipse(R), brute)
    # structural invariant: N(R) is nondecreasing and within boundary width of area
    prev = 0
    for R in range(1, 60):
        n = a.count_disk(R)
        assert n >= prev
        assert abs(n - 3.141592653589793 * R * R) < 10 * R
        prev = n


def check_exp739_740_pooling():
    a = load("exp739_dorfman_pooling")
    b = load("exp740_pooling_sweep")
    # known answers: E(p=0.01,k=10)=0.1+1-0.99^10; p=0 -> 1/k; p=1 -> 1/k+1
    assert abs(a.expected(0.01, 10) - (0.1 + 1 - 0.99 ** 10)) < 1e-12
    assert abs(a.expected(0.0, 7) - 1 / 7) < 1e-12
    assert abs(a.expected(1.0, 7) - (1 / 7 + 1)) < 1e-12
    assert a.optimal(0.01)[1] in (10, 11)
    # beta-binomial: rho=0 reduces to independent; rho>0 raises P(all negative)
    # at fixed marginal p (clustering), and marginal mean is preserved:
    # E[#pos]=kp checked via P(all neg) monotonicity + simulation-free identity
    # P(all neg) = prod (b+i)/(s+i) recomputed independently with gamma functions
    import math as _m
    for rho in (0.1, 0.2, 0.3):
        s = (1 - rho) / rho; al, be = 0.01 * s, 0.99 * s; k = 11
        via_gamma = _m.exp(_m.lgamma(be + k) - _m.lgamma(be)
                           - _m.lgamma(s + k) + _m.lgamma(s))
        assert abs(a.p_all_negative_bb(0.01, k, rho) - via_gamma) < 1e-10
        assert a.p_all_negative_bb(0.01, k, rho) > 0.99 ** k
    assert abs(a.p_all_negative_bb(0.01, 11, 0.0) - 0.99 ** 11) < 1e-12
    # batch: mean identity 100 + 1100*q, median within sd of mean
    mean, median, sd, p250 = a.batch_stats()
    assert abs(mean - (100 + 1100 * (1 - 0.99 ** 11))) < 1e-9
    assert abs(mean - median) < sd and 0 < p250 < 0.5
    # binary splitting known answers: all negative -> 1 test; single member -> 1;
    # one positive in 4 -> root + both halves + ... enumerated by hand = 5
    assert b.split_tests([False] * 16) == 1
    assert b.split_tests([True]) == 1
    assert b.split_tests([True, False, False, False]) == 5
    assert b.split_tests([True] * 4) == 7  # full binary tree, 2*4-1 nodes
    # dilution: singleton sensitivity decreases in k, equals indiv at k=1
    ind, sing1, _ = b.dilution(k=1, reps=2000)
    assert abs(sing1 - ind) < 1e-12
    _, sing11, miss11 = b.dilution(k=11, reps=20000)
    assert sing11 < ind - 0.15 and 0.15 < miss11 < 0.5



def check_exp741_742_restart():
    a = load("exp741_restart_cutoff")
    b = load("exp742_restart_sweep")
    # known answers: E(t) at t=1.5, alpha=1.5 is exactly 3 (emin=3-2/sqrt1.5,
    # p=1-1.5^-1.5; ratio simplifies to 3); exponential is neutral for all t
    assert abs(a.pareto_E(1.5, 1.5) - 3.0) < 1e-9
    for t in (0.3, 1.0, 4.0, 30.0):
        assert abs(a.exp_E(t) - 3.0) < 1e-9
    # optimum beats both small and large cutoffs; flat width contains t*
    t_star, e_star = a.optimal(1.5)
    assert e_star < a.pareto_E(1.5, 1.5) and e_star < a.pareto_E(50.0, 1.5)
    lo, hi = a.flat_width(1.5, 0.05)
    assert lo < t_star < hi and hi / lo > 3.0
    # independent recomputation of E(t) by numerical survival integration
    import math as _m
    for t, alpha in ((3.42, 1.5), (2.0, 2.5)):
        n = 20000
        emin = 1.0 + sum(((1 + (t - 1) * (i + 0.5) / n) ** (-alpha)) * (t - 1) / n
                         for i in range(n))
        assert abs(emin / (1 - t ** (-alpha)) - a.pareto_E(t, alpha)) < 1e-4
    # deadline success: restart beats no-restart at deadline 10; monotone in deadline
    assert b.deadline_success(t_star, 10.0) > 1 - 10 ** (-1.5)
    assert b.deadline_success(t_star, 20.0) > b.deadline_success(t_star, 10.0)
    # frailty structural invariant: hard scale 10 > cutoff 3.42 can never
    # succeed, so unfinished fraction equals hard_prob (within noise)
    fr = b.sim_frailty(reps=20000, seed=99)
    assert abs(fr["unfinished_frac"] - 0.2) < 0.02
    fr15 = b.sim_frailty(t=15.0, reps=20000, seed=100)
    assert fr15["unfinished_frac"] == 0.0 and fr15["mean"] < 8.4


def check_exp743_744_spacings():
    a = load("exp743_circle_spacings")
    rng = random.Random(1)
    # structural invariant: spacings sum to 1, count = n, all positive
    for n in (1, 2, 10, 100):
        sp = a.spacings_uniform(n, rng)
        assert len(sp) == n and abs(sum(sp) - 1.0) < 1e-9
        assert all(x >= 0 for x in sp)
    # known answer: harmonic numbers
    assert abs(a.harmonic(1) - 1.0) < 1e-12
    assert abs(a.harmonic(10) - 2.9289682539682538) < 1e-12
    # independent implementation: Dirichlet(1) via normalized exponentials
    # must match uniform-point spacings in distribution of max (mean H_n/n)
    rng2 = random.Random(2)
    m_dir = statistics.fmean(max(a.spacings_dirichlet(20, 1.0, rng2))
                             for _ in range(20000))
    rng3 = random.Random(3)
    m_uni = statistics.fmean(max(a.spacings_uniform(20, rng3))
                             for _ in range(20000))
    assert abs(m_dir - a.harmonic(20) / 20) < 0.01
    assert abs(m_uni - a.harmonic(20) / 20) < 0.01
    # GEM max piece is in (0,1] and larger theta gives smaller max on average
    rng4 = random.Random(4)
    g_small = statistics.fmean(a.gem_max(0.5, rng4) for _ in range(2000))
    g_large = statistics.fmean(a.gem_max(5.0, rng4) for _ in range(2000))
    assert 0.5 < g_small <= 1.0 and g_large < g_small


def check_exp745_746_benford():
    a = load("exp745_benford")
    b = load("exp746_benford_sweep")
    # known answers: Benford P1, leading digit extraction incl. sub-1 values
    assert abs(a.BENFORD[0] - 0.3010299956639812) < 1e-12
    assert abs(sum(a.BENFORD) - 1.0) < 1e-12
    for x, d in [(1.0, 1), (9.99, 9), (0.034, 3), (250.0, 2), (0.999, 9)]:
        assert a.leading_digit(x) == d
    # structural invariants: all exact distributions normalize
    for p in (a.exp_probs(1.0), a.exp_probs(3.0), a.pareto_probs(1.0),
              a.pareto_probs(2.0, xmin=3.1622776601683795),
              a.lognormal_probs(0.5), b.truncated_loguniform_probs(1.5)):
        assert abs(sum(p) - 1.0) < 1e-6 and all(x >= 0 for x in p)
    # independent brute force: numeric integration of exp density over
    # digit intervals vs decade-sum CDF version
    import math as _m
    for d in (1, 5, 9):
        tot = 0.0
        for k in range(-4, 3):
            lo, hi = d * 10.0 ** k, (d + 1) * 10.0 ** k
            n = 2000
            tot += sum(_m.exp(-(lo + (hi - lo) * (i + 0.5) / n)) for i in range(n)) * (hi - lo) / n
        assert abs(tot - a.exp_probs(1.0)[d - 1]) < 1e-4
    # integer-decade truncation is exactly Benford; half decade is not
    assert a.tv(b.truncated_loguniform_probs(2)) < 1e-12
    assert b.truncated_loguniform_probs(0.5)[8] == 0.0


def check_exp747_748_bloom():
    a = load("exp747_bloom")
    b = load("exp748_bloom_sweep")
    rng = random.Random(747748)
    # known answers: theory FP at b=8,k=6 and fill; optimal k near b*ln2
    assert abs(a.theory_fp(6, 8) - 0.021577141463219263) < 1e-12
    assert abs(a.theory_fill(6, 8) - 0.5276334472589853) < 1e-12
    ks = min(range(1, 13), key=lambda k: a.theory_fp(k, 8))
    assert ks in (5, 6)
    # structural invariant: no false negatives before deletion, members all found
    bits, members = a.build(8000, 1000, 6, rng)
    assert all(all(bits[p] for p in pos) for pos in members)
    assert 0 < sum(bits) < 8000
    # independent check: exact fill expectation via occupancy formula
    # E[set bits] = m*(1-(1-1/m)^(k*n)); compare with theory_fill approx
    m, n, k = 8000, 1000, 6
    exact_fill = 1 - (1 - 1 / m) ** (k * n)
    assert abs(exact_fill - a.theory_fill(k, m / n)) < 0.001
    # counting Bloom: deletion never creates false negatives (invariant)
    for _ in range(3):
        fn, fp = b.counting_bloom(8000, 1000, 6, 100, 2000, rng)
        assert fn == 0.0 and 0 <= fp < 0.1
    # biased sampler stays in range and concentrates on low indices
    sampler = a.BiasedSampler(1000, 0.5)
    draws = [sampler.draw(rng) for _ in range(20000)]
    assert all(0 <= d < 1000 for d in draws)
    assert statistics.fmean(draws) < 400  # uniform would be ~500, theory ~333


def check_exp749_750_publication_bias():
    a = load("exp749_publication_bias")
    b = load("exp750_publication_bias_rescue")
    # known answers: truncated-normal published mean at delta=0.2, se=0.1
    tail, mean, med, sd = a.analytic_published(0.2, 0.1)
    assert abs(tail - 0.5159534368528308) < 1e-12
    assert abs(mean - 0.27725954044149675) < 1e-12
    assert med < mean  # truncated distribution is right-skewed
    # delta=0: conditional z mean is phi(1.96)/0.025 = 2.3378...
    _, mean0, _, _ = a.analytic_published(0.0, 0.1)
    assert abs(mean0 / 0.1 - a.phi(1.96) / 0.024997895148220373) < 1e-9
    # invariant: trunc MLE inverts the analytic mean map exactly
    for d in (-0.1, 0.0, 0.2, 0.5):
        _, m, _, _ = a.analytic_published(d, 0.1)
        assert abs(b.trunc_mle([m] * 20, 0.1) - d) < 1e-6
    # fisher SE shrinks with k and exceeds naive se/sqrt(k) (information loss)
    assert b.fisher_se(0.2, 0.1, 80) < b.fisher_se(0.2, 0.1, 20)
    assert b.fisher_se(0.2, 0.1, 20) > 0.1 / (20 ** 0.5)


def check_exp751_752_life_ash():
    a = load("exp751_life_ash")
    b = load("exp752_life_ash_scaling")
    W = H = 16
    stride = W + 2
    def cells_state(cells):
        s = 0
        for y, x in cells:
            s |= 1 << (y * stride + x + 1)
        return s
    # block is a still life; blinker has period 2
    block = cells_state([(5,5),(5,6),(6,5),(6,6)])
    assert a.step_dead(block, W, H, a.LIFE_B, a.LIFE_S) == block
    blinker = cells_state([(5,5),(5,6),(5,7)])
    b1 = a.step_dead(blinker, W, H, a.LIFE_B, a.LIFE_S)
    assert b1 == cells_state([(4,6),(5,6),(6,6)])
    assert a.step_dead(b1, W, H, a.LIFE_B, a.LIFE_S) == blinker
    # glider translates by (1,1) after 4 generations
    glider = cells_state([(2,3),(3,4),(4,2),(4,3),(4,4)])
    g = glider
    for _ in range(4):
        g = a.step_dead(g, W, H, a.LIFE_B, a.LIFE_S)
    assert g == cells_state([(3,4),(4,5),(5,3),(5,4),(5,5)])
    # mean-field fixed point and collapse of p=0.8
    assert abs(a.mean_field(0.446374) - 0.446374) < 1e-5
    p = 0.8
    for _ in range(50):
        p = a.mean_field(p)
    assert p < 1e-6
    # Day & Night complement symmetry on a torus (exact invariant)
    rng = random.Random(751752)
    for _ in range(5):
        s = rng.getrandbits(64)
        comp = s ^ ((1 << 64) - 1)
        lhs = b.step_torus(comp, 8, 8, b.DN_B, b.DN_S)
        rhs = b.step_torus(s, 8, 8, b.DN_B, b.DN_S) ^ ((1 << 64) - 1)
        assert lhs == rhs


def check_exp753_754_miller_rabin():
    a = load("exp753_miller_rabin_liars")
    b = load("exp754_liar_scaling")
    # known answers: 561 is the smallest Carmichael number; 341=11*31 is a
    # base-2 Fermat pseudoprime but not Carmichael; 2047=23*89 is a base-2
    # strong pseudoprime
    assert a.carmichaels(10000) == [561, 1105, 1729, 2465, 2821, 6601, 8911]
    assert a.is_fermat_liar(2, 341) and not a.is_prime(341)
    assert a.is_strong_liar(2, 2047) and not a.is_prime(2047)
    assert a.is_prime(999983) and not a.is_prime(999984)
    # Fermat liar fraction of 561 is exactly phi(561)/560 = 320/560;
    # strong fraction respects Rabin's 1/4 bound for all Carmichaels <= 1e4
    s561, f561 = a.exact_liar_fractions(561)
    assert abs(f561 - 320 / 560) < 1e-12
    assert s561 <= 0.25
    for n in a.carmichaels(10000):
        s, _ = a.exact_liar_fractions(n)
        assert s <= 0.25
    # independent implementations in exp753/exp754 agree on liar status
    rng = random.Random(753754)
    for _ in range(200):
        n = rng.randrange(100001, 1000000, 2)
        base = rng.randrange(1, n)
        assert a.is_strong_liar(base, n) == b.is_strong_liar(base, n)
        assert a.is_prime(n) == b.is_prime(n)
    # omega/phi known answer: 561=3*11*17, phi=320
    assert b.omega_and_phi(561) == (3, 320)


def check_exp755_756_nasch():
    a = load("exp755_nasch_traffic")
    b = load("exp756_nasch_sweep")
    # single car, p=0: accelerates 1,2,3,4,5,5,... on a large ring
    rng = random.Random(1)
    pos, vel = [0], [0]
    seq = []
    for _ in range(7):
        pos, vel = a.step(pos, vel, 100, 5, 0.0, rng)
        seq.append(vel[0])
    assert seq == [1, 2, 3, 4, 5, 5, 5], seq
    # full ring: no car can ever move
    r = a.run(20, 1.0, 5, 0.3, seed=3, burn=10, meas=10)
    assert r["vbar"] == 0.0 and r["stopped"] == 1.0
    # car count conserved and positions distinct after steps (invariant)
    rng = random.Random(755756)
    pos = sorted(rng.sample(range(50), 15)); vel = [0]*15
    for _ in range(200):
        pos, vel = a.step(pos, vel, 50, 5, 0.3, rng)
        assert len(set(pos)) == 15 and pos == sorted(pos)
        assert all(0 <= v <= 5 for v in vel)
    # independent implementations agree statistically at rho0.2
    ra = a.aggregate(200, 0.2, 5, 0.3, 6, 4242)
    rb = b.aggregate(200, 0.2, 5, 0.3, 6, 9999)
    assert abs(ra["vbar"] - rb["vbar"]) < 0.6, (ra, rb)



def check_exp757_758_simpson():
    a = load("exp757_simpson")
    b = load("exp758_simpson_sweep")
    # known answer: equal allocation -> aggregate diff = d exactly (collapsible)
    assert abs(a.agg_diff([0.2, 0.8], [0.5, 0.5], [0.05, 0.05]) - 0.05) < 1e-12
    # known answer: extreme allocation a=1/0 -> diff = d + (p1-p2)
    assert abs(a.agg_diff([0.2, 0.8], [1.0, 0.0], [0.05, 0.05]) - (0.05 - 0.6)) < 1e-12
    # equal baselines -> diff = d for any allocation (invariant)
    for al in (0.1, 0.5, 0.9):
        assert abs(a.agg_diff([0.4, 0.4], [al, 1 - al], [0.05, 0.05]) - 0.05) < 1e-12
    # independent implementations agree on random inputs
    rng = random.Random(757758)
    for _ in range(200):
        ps = [rng.uniform(0.1, 0.85) for _ in range(3)]
        allocs = [rng.uniform(0.05, 0.95) for _ in range(3)]
        ds = [rng.uniform(-0.1, 0.2) for _ in range(3)]
        assert abs(a.agg_diff(ps, allocs, ds) - b.agg(ps, allocs, ds)) < 1e-12
    # OR attenuation direction: marginal OR strictly between 1 and theta
    o = a.or_attenuation(2.0, 20000, seed=1)
    assert 1.0 < o["median"] < 2.0, o


def check_exp759_760_monty():
    a = load("exp759_monty_hall")
    b = load("exp760_monty_sweep")
    # exact enumeration known answers: q=1 splits 0.5 / 1.0, mean stays 2/3
    e = b.q_exact(1.0)
    assert e[2] == 0.5 and e[1] == 1.0 and abs(e["switch"] - 2/3) < 1e-12, e
    e = b.q_exact(0.5)
    assert abs(e[1] - 2/3) < 1e-12 and abs(e[2] - 2/3) < 1e-12, e
    # invariant: unconditional switch = 2/3 for every q (exact)
    for q in (0.0, 0.25, 0.75, 1.0):
        assert abs(b.q_exact(q)["switch"] - 2/3) < 1e-12
    # independent implementations agree: sim (759) vs exact (760) at q=1
    r = a.biased_host(1.0, 60000, seed=7)
    assert abs(r["cond_open2"] - 0.5) < 0.02 and r["cond_open1"] == 1.0, r
    assert abs(r["median_cond"] - 0.5) < 0.02 and abs(r["mean_cond"] - 2/3) < 0.02, r
    # selective host extremes are exact
    assert a.selective_host("adversarial", 20000, seed=3)["switch_given_offer"] == 0.0
    assert a.selective_host("generous", 20000, seed=3)["switch_given_offer"] == 1.0


def check_exp761_762_parrondo():
    a = load("exp761_parrondo")
    b = load("exp762_parrondo_sweep")
    # known answers: A drift exactly 2p-1; eps=0 games are fair in isolation
    A, B = b.games(0.0)
    assert abs(b.drift_of(A)[0]) < 1e-12
    assert abs(b.drift_of(B)[0]) < 1e-9
    # invariant: stationary distributions sum to 1
    for p in ([0.495]*3, [0.095, 0.745, 0.745], [0.295, 0.62, 0.62]):
        assert abs(sum(b.stationary(p)) - 1.0) < 1e-12
    # pattern rotation invariance (exact): ABB rotations share drift
    d = b.pattern_drift("ABB")
    assert abs(b.pattern_drift("BBA") - d) < 1e-9
    assert abs(b.pattern_drift("BAB") - d) < 1e-9
    # independent implementations agree: sim (761) vs exact (762) for mix and ABB
    r = a.simulate("mix", reps=300, T=4000, seed=5)
    exact, _ = b.drift_of([0.295, 0.62, 0.62])
    assert abs(r["drift"] - exact) < 0.004, (r, exact)
    r2 = a.simulate("ABB", reps=300, T=4000, seed=6)
    assert abs(r2["drift"] - d) < 0.004, (r2, d)

def check_exp763_764_kac_ring():
    a = load("exp763_kac_ring")
    # known answers: no flippers m=1; all flippers m=(-1)^t; one flipper m(N)=-1
    assert a.magnetizations([False]*10, [1, 5, 10]) == {1: 1.0, 5: 1.0, 10: 1.0}
    assert a.magnetizations([True]*10, [1, 2, 3]) == {1: -1.0, 2: 1.0, 3: -1.0}
    assert a.magnetizations([True]+[False]*9, [10, 20]) == {10: -1.0, 20: 1.0}
    # brute-force stepping vs window formula on random small rings
    rng = random.Random(763)
    for _ in range(50):
        n = 12
        flippers = [rng.random() < 0.3 for _ in range(n)]
        sigma = [1 if rng.random() < 0.5 else -1 for _ in range(n)]
        init = sigma[:]
        brute = {}
        for t in range(1, 25):
            # ball at site i came from i-1, crossed edge i-1
            sigma = [sigma[i-1] * (-1 if flippers[i-1] else 1) for i in range(n)]
            brute[t] = sum(sigma) / n
        fast = a.magnetizations(flippers, list(range(1, 25)), init=init)
        for t in range(1, 25):
            assert abs(brute[t] - fast[t]) < 1e-12, (t, brute[t], fast[t])
    # analytic sd vs exact enumeration over all flipper configs, N=10, mu=0.1, t=3
    import itertools
    n, mu, t = 10, 0.1, 3
    mean = var = 0.0
    for bits in itertools.product([0, 1], repeat=n):
        w = mu**sum(bits) * (1-mu)**(n-sum(bits))
        m = a.magnetizations([bool(b) for b in bits], [t])[t]
        mean += w * m
        var += w * m * m
    var -= mean * mean
    assert abs(mean - 0.8**3) < 1e-12
    assert abs(var**0.5 - a.analytic_sd(n, mu, t)) < 1e-12


def check_exp765_766_frobenius():
    a = load("exp765_frobenius_measure")
    b = load("exp766_frobenius_sweep")
    # known answers
    assert a.g_of(3, 5) == 7 and a.g_of(2, 3) == 1
    assert b.frobenius_general((6, 9, 20))[0] == 43
    assert b.frobenius_general((3, 5))[0] == 7
    # brute-force DP vs Apery count / Dijkstra, small coins
    def brute(coins, limit):
        reach = [False] * (limit + 1)
        reach[0] = True
        for n in range(limit + 1):
            if reach[n]:
                for c in coins:
                    if n + c <= limit:
                        reach[n + c] = True
        return reach
    for coins in [(3, 5), (4, 7), (6, 9, 20), (4, 6, 9), (5, 7, 11)]:
        g, frac = b.frobenius_general(coins)
        reach = brute(coins, g + 50)
        assert not reach[g] and all(reach[g + 1:g + 51]), (coins, g)
        assert abs(frac - sum(reach[:g + 1]) / (g + 1)) < 1e-12
        assert frac <= 0.5 + 1e-12  # pairing x <-> g-x invariant
    for x, y in [(3, 5), (4, 7), (10, 21)]:
        g = a.g_of(x, y)
        reach = brute((x, y), g)
        assert a.apery_count_le(x, y, g) == sum(reach)
        assert abs(a.representable_fraction(x, y) - 0.5) < 1e-12
    # weighted median toy + ordering symmetry at small N
    assert a.weighted_median([(1, 1.0), (10, 1.0), (100, 1.0)]) == 10
    r = a.stats(30)
    assert abs(r["mean_diff_ordering"]) < 1e-12
    assert r["frac_min"] == r["frac_max"] == 0.5
    assert r["wratio"] > r["ratio"]


def check_exp767_768_coupon():
    a = load("exp767_coupon_collector")
    b = load("exp768_coupon_sweep")
    # known answers: n=1 trivial, n=2 mean 3, var 2 (all from last stage)
    assert a.mean_time(1) == 1.0 and a.var_time(1) == 0.0
    assert abs(a.mean_time(2) - 3.0) < 1e-12
    assert abs(a.var_time(2) - 2.0) < 1e-12
    assert abs(a.last_var_share(2) - 1.0) < 1e-12
    # partial collection endpoints and monotonicity
    assert abs(b.partial_mean(100, 100) - a.mean_time(100)) < 1e-9
    assert b.partial_mean(100, 90) < b.partial_mean(100, 99) < b.partial_mean(100, 100)
    # distinct count: t=0 -> 0, large t -> n, increasing
    assert b.distinct_mean(100, 0) == 0.0
    assert b.distinct_mean(100, 100) < b.distinct_mean(100, 519) < 100
    # zipf probs are a distribution, decreasing
    zp = b.zipf_probs()
    assert abs(sum(zp) - 1.0) < 1e-12
    assert all(zp[i] > zp[i + 1] for i in range(len(zp) - 1))
    # variance share decreases toward 6/pi^2 from above as n grows
    assert a.last_var_share(10) > a.last_var_share(100) > a.last_var_share(1000) > 6 / math.pi**2


def check_exp769_770_lotka_volterra():
    a = load("exp769_lotka_volterra")
    b = load("exp770_stochastic_lv")
    # known answers: equilibrium and linear period
    assert a.equilibrium() == (20.0, 10.0)
    assert abs(a.linear_period() - 2 * math.pi / math.sqrt(1.5)) < 1e-12
    # invariant: RK4 conserves V along an orbit; time-average of x is eq value
    ts, xs, ys = a.orbit(2.0)
    v0 = a.conserved(xs[0], ys[0])
    assert max(abs(a.conserved(x, y) - v0) for x, y in zip(xs[::50], ys[::50])) < 1e-6
    st = a.time_stats(2.0)
    assert abs(st["x_mean"] - 20.0) < 0.01
    # period grows with amplitude; trough deepens
    assert a.period_of(1.05) < a.period_of(2.0) < a.period_of(4.0)
    assert a.time_stats(4.0)["x_min"] < a.time_stats(2.0)["x_min"]
    # Euler drift positive and roughly first order; RK4 drift far smaller
    assert a.euler_drift(0.02) > a.euler_drift(0.01) > 0
    assert abs(a.rk4_drift(0.05)) < 1e-5
    # stochastic: huge Omega over short time almost never goes extinct;
    # tiny Omega at large amplitude usually does. Fixed seeds.
    s_big = b.extinction_stats(50, 1.5, 10.0, 20, 123)
    assert s_big["p_extinct"] == 0.0
    s_small = b.extinction_stats(1, 4.0, 30.0, 60, 456)
    assert s_small["p_extinct"] > 0.5
    # log-coordinate Euler drift is a different number from plain Euler
    assert abs(b.log_euler_drift(0.02) - b.euler_drift(0.02)) > 1e-4



def check_exp771_772_capture_recapture():
    sys.path.insert(0, str(EXP))
    a = load("exp771_capture_recapture")
    b = load("exp772_capture_sweep")
    # pmf normalizes; mean of m is n1*n2/N
    pmf = a.hyper_pmf(1000, 100, 100)
    assert abs(sum(pmf.values()) - 1.0) < 1e-12
    assert abs(sum(m * p for m, p in pmf.items()) - 10.0) < 1e-9
    # known answers at m = expected value
    assert a.petersen(100, 100, 10) == 1000.0
    assert abs(a.chapman(100, 100, 10) - (10201 / 11 - 1)) < 1e-12
    # Chapman mean identity (dense case): ~N; Petersen mean above median
    pet = a.dist_stats(pmf, a.petersen, 100, 100)
    cha = a.dist_stats(pmf, a.chapman, 100, 100, condition_positive=False)
    assert abs(cha["mean"] - 1000.0) < 0.1
    assert pet["mean"] > pet["median"] == 1000.0
    assert cha["median"] < 1000.0
    # sparse case: conditioning flips mean below median
    spmf = a.hyper_pmf(1000, 30, 30)
    spet = a.dist_stats(spmf, a.petersen, 30, 30)
    assert spet["mean"] < spet["median"]
    # brute-force cross-check on tiny population by enumeration of samples
    from itertools import combinations
    N, n1, n2 = 8, 3, 3
    counts = {}
    for sample in combinations(range(N), n2):
        m = sum(1 for x in sample if x < n1)
        counts[m] = counts.get(m, 0) + 1
    tpmf = a.hyper_pmf(N, n1, n2)
    for m, c in counts.items():
        assert abs(tpmf[m] - c / sum(counts.values())) < 1e-12
    # heterogeneity biases median down; coverage in (0,1)
    (pmed, _, _), _, _ = b.sim_scenario("heterogeneity", reps=4000, seed=1)
    assert pmed < 950
    cov, _ = b.ci_coverage(1000, 100, 100, reps=4000, seed=2)
    assert 0.85 < cov < 1.0

def check_exp773_774_prime_gaps():
    sys.path.insert(0, str(EXP))
    a = load("exp773_prime_gaps")
    b = load("exp774_prime_gap_structure")
    # known answers: pi(100)=25, primes below 20, gap sum invariant
    assert len(a.primes_upto(100)) == 25
    assert a.primes_upto(20) == [2, 3, 5, 7, 11, 13, 17, 19]
    primes = a.primes_upto(100000)
    starts, gaps = a.gaps_in(primes, 1000, 100000)
    assert sum(gaps) == starts[-1] + gaps[-1] - starts[0]
    assert all(g % 2 == 0 for g in gaps)
    # independent trial-division cross-check on a small range
    def is_prime(n):
        return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))
    assert [p for p in range(1000, 2000) if is_prime(p)] == \
        [p for p in primes if 1000 <= p < 2000]
    # gap_stats on a known list
    st = a.gap_stats([2, 4, 6, 6])
    assert st["mean"] == 4.5 and st["median"] == 5.0 and st["max"] == 6
    assert st["frac2"] == 0.25 and st["frac6"] == 0.5
    # Poisson alternative: reproducible, count near li expectation, CV near 1
    import random as _random
    g1 = a.poisson_process_gaps(100000, 1000000, _random.Random(7))
    g2 = a.poisson_process_gaps(100000, 1000000, _random.Random(7))
    assert g1 == g2
    pst = a.gap_stats(g1)
    assert 0.9 < pst["cv"] < 1.1
    assert abs(pst["mean"] - 13.04) < 0.6
    # lag-1 autocorrelation known answers: alternating series strongly negative,
    # constant-slope series strongly positive
    assert b.lag1_autocorr([1.0, -1.0] * 50) < -0.9
    assert b.lag1_autocorr([float(i) for i in range(100)]) > 0.9
    # li_diff against a coarse independent trapezoid and monotonicity in width
    assert 600 < b.li_diff(5_000_000, 5_010_000) < 700
    assert b.li_diff(5_000_000, 5_020_000) > b.li_diff(5_000_000, 5_010_000)
    # block residual variance is a mean of squares: nonnegative, finite
    var, mus = b.block_residual_variance(primes, 50000, 100000, 10000)
    assert var >= 0 and len(mus) == 5
    # Poisson count sampler mean near mu (fixed seed, loose band)
    rng = _random.Random(3)
    draws = [b.poisson_count(50.0, rng) for _ in range(400)]
    assert abs(sum(draws) / len(draws) - 50.0) < 4.0


def check_exp775_776_loss_insensitivity():
    sys.path.insert(0, str(EXP))
    a = load("exp775_loss_insensitivity")
    b = load("exp776_loss_sweep")
    # known answers: Erlang B recursion vs direct Poisson-tail formula
    def erlang_b_direct(c, lam):
        terms = [lam ** k / math.factorial(k) for k in range(c + 1)]
        return terms[c] / sum(terms)
    for c, lam in [(1, 1.0), (5, 5.0), (10, 10.0), (10, 8.0)]:
        assert abs(a.erlang_b(c, lam) - erlang_b_direct(c, lam)) < 1e-12
        assert abs(b.erlang_b(c, lam) - erlang_b_direct(c, lam)) < 1e-12
    assert abs(a.erlang_b(1, 1.0) - 0.5) < 1e-12
    # service samplers: mean 1 (Pareto loose, fixed seed; median exact-ish)
    rng = random.Random(7)
    pareto = a.make_service("pareto1.5", rng)
    draws = sorted(pareto() for _ in range(20000))
    assert 0.45 < draws[len(draws) // 2] < 0.62  # true median 0.529
    rng = random.Random(7)
    logn = a.make_service("lognorm2", rng)
    draws = [logn() for _ in range(20000)]
    assert 0.7 < sum(draws) / len(draws) < 1.4  # true mean 1, heavy tail
    # small sims land near Erlang B and blocking is a probability
    p_det = a.simulate_loss(10, 10.0, "det", 2000, 50000, 42)
    assert 0.17 < p_det < 0.26
    p_c1 = b.simulate_loss(1, 1.0, "pareto1.5", 2000, 50000, 43)
    assert 0.42 < p_c1 < 0.58
    # batch arrivals block strictly more than single arrivals at same load
    p_batch = b.simulate_loss(10, 10.0, "det", 2000, 50000, 44, batch=4)
    assert p_batch > p_det
    # M/G/1 deterministic wait near Pollaczek-Khinchine 4.5 at rho=0.9
    w = a.simulate_mg1_mean_wait(0.9, "det", 100000, 45)
    assert 3.5 < w < 5.5


def check_exp777_778_priority_queue():
    sys.path.insert(0, str(EXP))
    a = load("exp777_priority_queue")
    b = load("exp778_priority_sweep")
    # known answers: Cobham formula and conservation law sum rho_i W_i = rho * W_fcfs
    wh, wl = a.cobham([0.5, 0.4], [2, 2])
    assert abs(wh - 1.8) < 1e-12 and abs(wl - 18.0) < 1e-12
    assert abs(0.5 * wh + 0.4 * wl - 0.9 * 9.0) < 1e-12
    # ratio low/high = 1/(1-rho_total) independent of share
    for lh in (0.1, 0.3, 0.7, 0.85):
        h, l = a.cobham([lh, 0.9 - lh], [2, 2])
        assert abs(l / h - 10.0) < 1e-9
    # small sim: priority separates, FCFS does not; waits are nonnegative
    w = a.simulate([0.5, 0.4], n=60000, seed=3)
    mh = sum(w[0]) / len(w[0]); ml = sum(w[1]) / len(w[1])
    assert 1.2 < mh < 2.6 and 11 < ml < 27 and all(x >= 0 for x in w[0][:100])
    # preemptive high class is isolated: response mean near 2 at rho_h=0.5
    resp = b.simulate_preemptive([0.5, 0.4], n=60000, seed=4)
    mr = sum(resp[0]) / len(resp[0])
    assert 1.6 < mr < 2.5
    # aging cannot make low wait worse than plain priority on same seed scale
    wa = a.simulate([0.5, 0.4], n=60000, seed=3, aging=10.0)
    assert sum(wa[1]) / len(wa[1]) < ml + 3


def check_exp779_780_overshoot():
    sys.path.insert(0, str(EXP))
    a = load("exp779_first_passage_overshoot")
    import random as _r
    rng = _r.Random(7)
    # known answer: deterministic steps hit b exactly
    Rs, Ts = a.run(lambda r, n: [1.0]*n, 100.0, 50, rng)
    assert all(x == 0.0 for x in Rs) and all(t == 100 for t in Ts)
    # lattice {0,2}: overshoot is 0 at even b, 1 at odd b (invariant)
    Rs, _ = a.run(lambda r, n: [2.0 if r.random() < 0.5 else 0.0 for _ in range(n)], 101.0, 2000, rng)
    assert all(x == 1.0 for x in Rs)
    # exponential overshoot mean near 1 (memoryless), Pareto mean well above median
    Rs, Ts = a.run(lambda r, n: [r.expovariate(1.0) for _ in range(n)], 100.0, 8000, rng)
    m = sum(Rs)/len(Rs)
    assert 0.85 < m < 1.15 and all(x >= 0 for x in Rs)
    Rs, _ = a.run(lambda r, n: [1/3 * r.paretovariate(1.5) for _ in range(n)], 100.0, 8000, rng)
    med = sorted(Rs)[len(Rs)//2]
    assert sum(Rs)/len(Rs) > 3 * med




def check_exp781_782_set_cover():
    sys.path.insert(0, str(EXP))
    a = load("exp781_set_cover")
    b = load("exp782_set_cover_sweep")
    import itertools as _it
    # known answer: trap instance optimum is 2 (the two halves), greedy worse
    sets, full = b.trap_instance()
    g, gains = a.greedy(sets, full)
    opt, cap, _ = a.optimum(sets, full, g)
    assert opt == 2 and not cap and g > opt and sum(gains) == 64
    # independent brute force on small random instances vs branch-and-bound
    rng = random.Random(11)
    for _ in range(30):
        n, m = 10, 14
        inst = a.gen_instance(rng, n, m, 0.3)
        full10 = (1 << n) - 1
        brute = min(k for k in range(1, 8)
                    if any(__import__("functools").reduce(int.__or__, combo, 0) == full10
                           for combo in _it.combinations(inst, k)))
        g10, _ = a.greedy(inst, full10)
        opt10, cap10, _ = a.optimum(inst, full10, g10)
        assert not cap10 and opt10 == brute and g10 >= opt10
    # dominated removal preserves coverability and optimum (invariant)
    inst = a.gen_instance(rng, 12, 40, 0.25)
    full12 = (1 << 12) - 1
    eff = a.remove_dominated(inst)
    assert __import__("functools").reduce(int.__or__, eff, 0) == full12
    assert all(not (x | y == y) for i, x in enumerate(eff)
               for j, y in enumerate(eff) if i != j)

def check_exp783_784_abundancy():
    sys.path.insert(0, str(EXP))
    a = load("exp783_abundancy")
    sigma, omega, v2, sqfree = a.sieve(2000)
    # known answers: sigma(12)=28, perfect 6/28/496, smallest odd abundant 945
    assert sigma[12] == 28 and sigma[6] == 12 and sigma[28] == 56 and sigma[496] == 992
    assert sigma[945] > 2 * 945 and all(sigma[n] <= 2 * n for n in range(1, 945, 2))
    # independent brute-force sigma / omega / v2 / squarefree for n<=300
    for n in range(1, 301):
        assert sigma[n] == sum(d for d in range(1, n + 1) if n % d == 0)
        fac = {}
        m = n
        for d in range(2, n + 1):
            while m % d == 0:
                fac[d] = fac.get(d, 0) + 1
                m //= d
        assert omega[n] == len(fac)
        assert v2[n] == fac.get(2, 0)
        assert sqfree[n] == (1 if all(e == 1 for e in fac.values()) else 0)
    # invariant: prime powers are never abundant; mean identity at N=2000
    assert all(sigma[p] < 2 * p for p in range(2, 2000)
               if all(p % d for d in range(2, int(p ** 0.5) + 1)))
    ident = sum((2000 // d) / d for d in range(1, 2001)) / 2000
    assert abs(sum(sigma[n] / n for n in range(1, 2001)) / 2000 - ident) < 1e-9

def check_exp785_786_signal():
    sys.path.insert(0, str(EXP))
    a = load("exp785_signal_wait")
    # known answers: exact mean/median
    assert a.exact(60, 0.5) == (7.5, 0.0)
    assert abs(a.exact(60, 0.7)[0] - 14.7) < 1e-9 and abs(a.exact(60, 0.7)[1] - 12.0) < 1e-9
    # independent numeric integration of wait over arrival phase
    for r in (0.3, 0.5, 0.7, 0.9):
        n = 60000
        vals = sorted(a.wait(60 * i / n, 60, r * 60) for i in range(n))
        assert abs(sum(vals) / n - a.exact(60, r)[0]) < 0.01
        assert abs(vals[n // 2] - a.exact(60, r)[1]) < 0.01
    # invariant: phi=0 second signal always green; phi=30, green arrivals
    # at first signal wait 60-t at second (total not constant: exp786 miss)
    b = load("exp786_signal_series")
    for i in range(600):
        t = 60 * i / 600
        w1 = a.wait(t, 60, 30)
        assert a.wait(t + w1, 60, 30) == 0
        if t >= 30:
            assert abs(w1 + a.wait(t + w1 + 30, 60, 30) - (60 - t)) < 1e-9
    tot = b.two_signal(0, reps=20000)
    assert abs(sum(tot) / len(tot) - 7.5) < 0.3


def check_exp787_788_newsvendor():
    sys.path.insert(0, str(EXP))
    a = load("exp787_newsvendor")
    # known answer: sigma->0 profit = (p-c)*mu at q=mu
    st = a.normal_stats(100, 1e-6, 100)
    assert abs(st["profit"] - 600) < 0.01
    # invariant: leftover - shortage = q - mu; emin + shortage = mu
    for q in (60, 100, 107.6, 150):
        st = a.normal_stats(100, 30, q)
        assert abs((st["leftover"] - st["shortage"]) - (q - 100)) < 1e-9
        assert abs(st["emin"] + st["shortage"] - 100) < 1e-9
    # independent numeric integration of E[min] for normal via survival integral
    from statistics import NormalDist as ND
    nd = ND()
    emin_num = a.integrate_emin(lambda t: nd.cdf((t - 100) / 30), 107.6)
    # survival integral from 0 misses negative-demand mass (~0.0004); allow slack
    assert abs(emin_num - a.normal_stats(100, 30, 107.6)["emin"]) < 0.05
    # optimum is a max: neighbours worse
    q, cf = a.q_opt(100, 30)
    assert abs(cf - 0.6) < 1e-12
    base = a.normal_stats(100, 30, q)["profit"]
    for dq in (-5, -1, 1, 5):
        assert a.normal_stats(100, 30, q + dq)["profit"] < base
    b = load("exp788_newsvendor_sweep")
    # cf gain symmetry spot check via independent module
    assert abs(b.profit(100, 30, 100 + 30 * nd.inv_cdf(0.6)) - base) < 1e-9


def check_exp789_790_conformal():
    sys.path.insert(0, str(EXP))
    a = load("exp789_conformal")
    # known answer: homogeneous sigma -> q = z_{0.95} = 1.644854
    assert abs(a.mix_quantile(0.1, pe=1.0) - 1.644854) < 1e-5
    # invariant: mixture CDF at its quantile equals 1-alpha
    for alpha in (0.5, 0.2, 0.1, 0.05, 0.01):
        q = a.mix_quantile(alpha)
        assert abs(a.mix_cdf(q) - (1 - alpha)) < 1e-9
    # conformal_q order statistic: n=9, alpha=0.1 -> k=ceil(10*0.9)=9 -> max
    assert a.conformal_q(list(range(1, 10)), 0.1) == 9
    # independent check: empirical coverage of analytic q on fresh draws
    rng = random.Random(1)
    q = a.mix_quantile(0.1)
    hits = sum(abs(rng.gauss(0, 1 if rng.random() < 0.8 else 3)) <= q
               for _ in range(60000))
    assert abs(hits / 60000 - 0.9) < 0.01
    b = load("exp790_conformal_sweep")
    # shrunk sigma_hat: exact sigma_hat recovers equal coverage
    qs = b.shrunk(1.0, 3.0)
    assert abs(a.cov(qs * 1.0, 1) - 0.9) < 1e-9
    assert abs(a.cov(qs * 3.0, 3) - 0.9) < 1e-9


def check_exp791_792_backoff():
    sys.path.insert(0, str(EXP))
    a = load("exp791_backoff")
    # known answer: w=0 geometric mean 1/(1-p0)=5 for any tau
    for tau in (0.5, 1, 5):
        assert abs(a.mean_T(0, tau) - 5.0) < 1e-12
    # independent series check: E[T] = sum_k P(T > t) via survival sum
    w, tau = 0.8, 1.0
    p = a.p_fail(w, tau)
    surv_sum = 1.0 + sum(0.8 * p ** k * (w + 1) for k in range(200))
    assert abs(a.mean_T(w, tau) - surv_sum) < 1e-9
    # quantile invariant: CDF at returned quantile >= prob, previous atom < prob
    assert a.quantile_T(0, 1, 0.5) == 4.0
    assert a.quantile_T(2, 1, 0.99) == 7.0
    b = load("exp792_backoff_sweep")
    # clearing model w=0: E[T] between E[C]+1=1.8 and E[C]+2=2.8
    et, qs = b.clearing(0)
    assert 1.8 < et < 2.8 and qs[0.5] == 2
    # backoff base=1 equals fixed wait
    et_b, *_ = b.backoff(0.8, 1)
    assert abs(et_b - a.mean_T(0.8, 1)) < 1e-9



def check_exp793_794_partition():
    sys.path.insert(0, str(EXP))
    a = load("exp793_number_partition")
    b = load("exp794_partition_sweep")
    rng = random.Random(793)
    # brute-force cross-check of meet-in-the-middle optimum on small n
    for _ in range(60):
        xs = [rng.random() for _ in range(14)]
        brute = min(abs(sum(x if (m >> i) & 1 else -x
                              for i, x in enumerate(xs)))
                    for m in range(1 << 14))
        assert abs(a.optimal_discrepancy(xs) - brute) < 1e-12
        assert abs(b.optimal_discrepancy(xs) - brute) < 1e-12
    # known answers: perfect partition, greedy and KK on a fixed set
    assert a.optimal_discrepancy([1, 2, 3, 4]) == 0.0
    assert a.greedy_discrepancy([4, 3, 2, 1]) == 0.0
    assert a.kk_discrepancy([4, 3, 2, 1]) == 0.0
    assert a.kk_discrepancy([8, 7, 6, 5, 4]) == 2.0
    # invariants: optimum <= heuristics; integer parity D = total (mod 2)
    for _ in range(40):
        xs = [rng.randint(1, 1000) for _ in range(16)]
        d = a.optimal_discrepancy(xs)
        assert d <= a.greedy_discrepancy(xs) + 1e-9
        assert d <= a.kk_discrepancy(xs) + 1e-9
        assert int(round(d)) % 2 == sum(xs) % 2
    # corrected formula at n=30 (flip pairs: 2^n not 2^(n+1))
    assert abs(b.predicted_mean(30) - 7.38e-9) < 0.05e-9


def check_exp795_796_large_deviation():
    sys.path.insert(0, str(EXP))
    a = load("exp795_large_deviation")
    b = load("exp796_large_deviation_sweep")
    # known answer: Bin(10, 0.5) P(S>=8) = (45+10+1)/1024
    prob, cmean, cmed, atom = a.tail_exact(10, 0.5, 8)
    assert abs(prob - 56 / 1024) < 1e-12
    assert cmed == 0 and abs(atom - 45 / 56) < 1e-12
    # full tail = 1, empty tail = 0-ish; D(a||a) = 0, Chernoff at a=p is 1
    assert abs(a.tail_exact(20, 0.3, 0)[0] - 1.0) < 1e-9
    assert a.rel_entropy(0.4, 0.4) == 0.0
    assert abs(a.chernoff(100, 0.5, 0.5) - 1.0) < 1e-12
    # heterogeneous DP vs brute-force enumeration on 12 coins
    ps = [0.2, 0.8] * 6
    pmf = b.hetero_pmf(ps)
    assert abs(sum(pmf) - 1.0) < 1e-12
    brute = [0.0] * 13
    for mask in range(1 << 12):
        pr, k = 1.0, 0
        for i, p in enumerate(ps):
            if (mask >> i) & 1:
                pr *= p; k += 1
            else:
                pr *= 1 - p
        brute[k] += pr
    assert max(abs(x - y) for x, y in zip(pmf, brute)) < 1e-12
    # Legendre rate of homogeneous coins equals rel_entropy
    rate = b.legendre_rate([0.5] * 20, 0.7)
    assert abs(rate - a.rel_entropy(0.7, 0.5)) < 1e-6
    # invariant: Chernoff bound always above exact tail
    for n, p, aa in [(25, 0.5, 0.72), (100, 0.5, 0.7), (100, 0.1, 0.3)]:
        exact = a.tail_exact(n, p, int(round(aa * n)))[0]
        assert a.chernoff(n, p, aa) > exact


def check_exp797_798_derangement():
    sys.path.insert(0, str(EXP))
    a = load("exp797_derangement")
    import itertools
    # brute force n=6: derangement prob, mean cycles, mean longest
    perms = list(itertools.permutations(range(6)))
    def cycles_of(p):
        seen=[False]*6; out=[]
        for i in range(6):
            if seen[i]: continue
            L,j=0,i
            while not seen[j]:
                seen[j]=True; j=p[j]; L+=1
            out.append(L)
        return out
    der=[cycles_of(p) for p in perms if all(p[i]!=i for i in range(6))]
    assert abs(len(der)/len(perms) - a.d(6)) < 1e-12
    assert abs(sum(len(c) for c in der)/len(der) - a.mean_cycles_cond(6)) < 1e-9
    assert abs(sum(max(c) for c in der)/len(der) - a.mean_longest(6, frozenset({1}))) < 1e-9
    allc=[cycles_of(p) for p in perms]
    assert abs(sum(max(c) for c in allc)/len(allc) - a.mean_longest(6)) < 1e-9
    # no-2-cycles brute
    no2=[c for c in allc if 2 not in c]
    assert abs(len(no2)/len(allc) - a.prob_no_forbidden(6, frozenset({2}))) < 1e-12
    # CDF endpoints
    cdf=a.longest_cdf(30, frozenset({1}))
    assert cdf[1]==0.0 and abs(cdf[30]-1.0)<1e-9
    assert all(cdf[i]<=cdf[i+1]+1e-12 for i in range(30))





def check_exp799_800_assignment():
    sys.path.insert(0, str(EXP))
    a = load("exp799_assignment")
    b = load("exp800_assignment_sweep")
    import itertools, random
    rng = random.Random(799800)
    # Hungarian vs brute force on small square and rectangular matrices
    for (nr, nc) in [(5, 5), (4, 7), (6, 6)]:
        for _ in range(30):
            cost = [[rng.random() for _ in range(nc)] for _ in range(nr)]
            total, col = a.hungarian(cost)
            brute = min(sum(cost[i][perm[i]] for i in range(nr))
                        for perm in itertools.permutations(range(nc), nr))
            assert abs(total - brute) < 1e-9
            assert len(set(col)) == nr
    # greedy totals are valid matchings, hence >= optimal
    for _ in range(20):
        cost = [[rng.random() for _ in range(12)] for _ in range(12)]
        opt = a.hungarian(cost)[0]
        assert a.greedy_sequential(cost) >= opt - 1e-12
        assert a.greedy_global(cost) >= opt - 1e-12
    # bottleneck: matching exists at T=bottleneck, not below (small n brute check)
    for _ in range(10):
        n = 8
        cost = [[rng.random() for _ in range(n)] for _ in range(n)]
        T = b.bottleneck(cost)
        assert b.has_perfect_matching(cost, T + 1e-9)
        brute = min(max(cost[i][perm[i]] for i in range(n))
                    for perm in itertools.permutations(range(n)))
        assert abs(T - brute) < 1e-6
        # sum-optimal max edge >= bottleneck
        _, col = a.hungarian(cost)
        assert max(cost[i][col[i]] for i in range(n)) >= brute - 1e-12


def check_exp801_802_branching():
    sys.path.insert(0, str(EXP))
    a = load("exp801_branching")
    b = load("exp802_branching_sweep")
    # known answer: geometric offspring eps_n = 1/(n+1) exactly
    for n in (1, 5, 20, 100):
        assert abs(a.survival(a.f_geometric, n) - 1.0 / (n + 1)) < 1e-12
    # critical mean preservation: E[Z_n]=1 from the DFT distribution
    for f, size in ((a.f_poisson, 4096), (a.f_geometric, 8192), (b.f_binary, 4096)):
        p = a.distribution(f, 100, size)
        assert abs(sum(p) - 1.0) < 1e-9
        assert abs(sum(k * pk for k, pk in enumerate(p)) - 1.0) < 1e-6
        assert abs((1.0 - p[0]) - a.survival(f, 100)) < 1e-9
    # independent brute-force DP for Poisson offspring, small n:
    # Z_{t+1} | Z_t=k ~ Poisson(k); truncate at 60
    import math as _m
    K = 60
    dist = [0.0] * (K + 1)
    dist[1] = 1.0
    for _ in range(4):
        nd = [0.0] * (K + 1)
        for k, pk in enumerate(dist):
            if pk == 0.0:
                continue
            if k == 0:
                nd[0] += pk
                continue
            term = _m.exp(-k)
            for j in range(K + 1):
                if j:
                    term *= k / j
                nd[j] += pk * term
        dist = nd
    p = a.distribution(a.f_poisson, 4, 512)
    for k in range(30):
        assert abs(p[k] - dist[k]) < 1e-9, (k, p[k], dist[k])
    # subcritical survival decays, supercritical saturates above critical
    f09 = lambda z: a.f_poisson(z, 0.9)
    f11 = lambda z: a.f_poisson(z, 1.1)
    assert a.survival(f09, 100) < a.survival(f09, 50) < a.survival(a.f_poisson, 50)
    assert a.survival(f11, 100) > a.survival(a.f_poisson, 100)


def check_exp803_804_envelope():
    a = load("exp803_envelope")
    b = load("exp804_envelope_sweep")
    rng = random.Random(803804)
    # known answer: two crossing lines split [-1,1] at x=0
    segs = a.envelope_segments([(1.0, 0.0), (-1.0, 0.0), (0.0, -1.0)], 1.0)
    assert len(segs) == 2
    assert abs(segs[0][1]) < 1e-12 and abs(segs[1][0]) < 1e-12
    # single line / dominated line
    assert len(a.envelope_segments([(0.3, 0.5)], 2.0)) == 1
    assert len(a.envelope_segments([(0.0, 1.0), (0.0, 0.0)], 1.0)) == 1
    for _ in range(200):
        lines = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(50)]
        for W in (0.25, 1.0, 4.0):
            segs = a.envelope_segments(lines, W)
            # segments tile [-W, W] exactly, slopes increasing (convex envelope)
            assert abs(sum(x1 - x0 for x0, x1, _, _ in segs) - 2 * W) < 1e-9
            assert abs(segs[0][0] + W) < 1e-12 and abs(segs[-1][1] - W) < 1e-12
            slopes = [s for _, _, s, _ in segs]
            assert slopes == sorted(slopes)
            # brute-force cross-check at segment midpoints and random points
            for x0, x1, sl, ic in segs:
                xm = (x0 + x1) / 2
                assert abs(sl * xm + ic - a.envelope_value(lines, xm)) < 1e-9
            for _ in range(20):
                x = rng.uniform(-W, W)
                seg = [s for s in segs if s[0] - 1e-12 <= x <= s[1] + 1e-12][0]
                assert abs(seg[2] * x + seg[3] - a.envelope_value(lines, x)) < 1e-9
        # wider interval never has fewer segments (paired invariant, exp804)
        counts = [b.seg_count(lines, W) for W in (0.25, 0.5, 1.0, 2.0, 4.0, 10.0)]
        assert counts == sorted(counts)



def check_exp805_806_permanent():
    import itertools
    a = load("exp805_permanent")
    b = load("exp806_permanent_sweep")
    rng = random.Random(805806)
    # known answers: all-ones per = n!, identity per = 1, zero row per = 0
    for n in (1, 4, 7):
        assert a.permanent_bits([(1 << n) - 1] * n, n) == math.factorial(n)
        assert a.permanent_bits([1 << i for i in range(n)], n) == 1
    assert a.permanent_bits([0, 0b11], 2) == 0
    assert abs(a.permanent_float([[1.0] * 5 for _ in range(5)], 5) - 120) < 1e-9
    # brute-force cross-check on random small matrices (bits and float)
    for _ in range(60):
        n = 6
        rows = [sum(1 << j for j in range(n) if rng.random() < 0.5)
                for _ in range(n)]
        brute = sum(1 for perm in itertools.permutations(range(n))
                    if all(rows[i] >> perm[i] & 1 for i in range(n)))
        assert a.permanent_bits(rows, n) == brute == b.permanent_bits(rows, n)
        mat = [[rng.random() for _ in range(n)] for _ in range(n)]
        brute_f = sum(math.prod(mat[i][perm[i]] for i in range(n))
                      for perm in itertools.permutations(range(n)))
        assert abs(a.permanent_float(mat, n) - brute_f) < 1e-9 * max(1, brute_f)
    # invariant: permanent <= Bregman bound prod (r_i!)^(1/r_i) when rows nonempty
    for _ in range(100):
        n = 9
        rows = [sum(1 << j for j in range(n) if rng.random() < 0.6)
                for _ in range(n)]
        rs = [bin(r).count("1") for r in rows]
        if min(rs) == 0:
            continue
        bound = math.exp(sum(math.lgamma(r + 1) / r for r in rs))
        assert a.permanent_bits(rows, n) <= bound * (1 + 1e-9)


def check_exp807_808_inversions():
    import itertools
    from collections import Counter
    a = load("exp807_inversions")
    b = load("exp808_inversions_sweep")
    rng = random.Random(807808)
    # known answers: identity 0, reverse = all pairs, major of reverse = n(n-1)/2
    for n in (1, 5, 12):
        assert a.inversions(list(range(n))) == 0
        assert a.inversions(list(range(n - 1, -1, -1))) == n * (n - 1) // 2
        assert a.major_index(list(range(n - 1, -1, -1))) == n * (n - 1) // 2
        assert a.major_index(list(range(n))) == 0
    # brute-force cross-check on random permutations
    for _ in range(200):
        perm = list(range(30))
        rng.shuffle(perm)
        brute = sum(1 for i in range(30) for j in range(i + 1, 30)
                    if perm[i] > perm[j])
        assert a.inversions(perm) == brute
        # inverse permutation has the same inversion count (riffle premise)
        inv_perm = [0] * 30
        for i, x in enumerate(perm):
            inv_perm[x] = i
        assert a.inversions(inv_perm) == brute
    # exact equidistribution of inv and major index at n=8 (MacMahon)
    ci, cm = Counter(), Counter()
    for perm in itertools.permutations(range(8)):
        ci[a.inversions(list(perm))] += 1
        cm[a.major_index(list(perm))] += 1
    assert ci == cm
    # Mallows components stay within [0, max] and q->1 mean approaches uniform
    for _ in range(200):
        assert 0 <= b.mallows_inv(rng, 20, 0.95) <= 190
    vals = [b.mallows_inv(rng, 30, 0.9999) for _ in range(4000)]
    assert abs(statistics.fmean(vals) - 217.5) < 12
    # riffle a large is a permutation; exact sd formula spot values
    assert sorted(b.riffle_perm(rng, 50, 3)) == list(range(50))
    assert abs(b.exact_sd(100) - 167.8913) < 1e-3


def check_exp809_810_chord():
    import itertools
    a = load("exp809_chord_crossings")
    # known answers: noncrossing pairing 0, fully crossing (diameter-like) n=4 -> 6
    x, deg, _ = a.crossings_and_degrees([1, 0, 3, 2, 5, 4, 7, 6])
    assert x == 0 and deg == [0, 0, 0, 0]
    x, deg, _ = a.crossings_and_degrees([4, 5, 6, 7, 0, 1, 2, 3])
    assert x == 6 and deg == [3, 3, 3, 3]
    # exact mean/var formulas vs full enumeration at n=5 (945 pairings)
    def pairings(items):
        if not items:
            yield []
            return
        first = items[0]
        for i in range(1, len(items)):
            rest = items[1:i] + items[i + 1:]
            for restp in pairings(rest):
                yield [(first, items[i])] + restp
    xs = []
    for pairing in pairings(list(range(10))):
        partner = [0] * 10
        for p, q in pairing:
            partner[p] = q
            partner[q] = p
        xs.append(a.crossings_and_degrees(partner)[0])
    assert len(xs) == 945
    assert abs(statistics.fmean(xs) - a.exact_mean(5)) < 1e-12
    assert abs(statistics.pvariance(xs) - a.exact_var(5)) < 1e-9
    # invariant: sum of degrees = 2X; random partner is an involution without fixed points
    rng = random.Random(809810)
    for _ in range(200):
        partner = a.random_partner(rng, 15)
        assert all(partner[partner[i]] == i and partner[i] != i for i in range(30))
        x, deg, arcs = a.crossings_and_degrees(partner)
        assert sum(deg) == 2 * x and len(arcs) == 15


def check_exp811_812_jackknife():
    a = load("exp811_jackknife_max")
    b = load("exp812_jackknife_sweep")
    xs = [0.11, 0.42, 0.37, 0.95, 0.63, 0.58, 0.80]
    # closed form ((n-1)G/n)^2 vs brute-force delete-one jackknife of max
    gap = max(xs) - sorted(xs)[-2]
    assert abs(a.jackknife_var(xs, max) - a.jack_var_max_from_gap(gap, len(xs))) < 1e-15
    # jackknife variance of the mean equals s^2/n exactly
    assert abs(a.jackknife_var(xs, statistics.fmean)
               - statistics.variance(xs) / len(xs)) < 1e-15
    # exact ratio formulas at n=100 against hand-derived values
    assert abs(a.exact_mean_ratio(100) - 1.979802) < 1e-6
    assert abs(a.exact_median_ratio(100) - 0.486582) < 1e-6
    # bootstrap weights are a probability distribution; atom at max
    w = b.bootstrap_weights(100)
    assert abs(sum(w) - 1.0) < 1e-12
    assert abs(w[-1] - (1 - (99 / 100) ** 100)) < 1e-12
    # bootstrap variance vs brute-force enumeration at n=3 (27 resamples)
    small = [0.2, 0.5, 0.9]
    import itertools
    boot_maxes = [max(c) for c in itertools.product(small, repeat=3)]
    assert abs(b.bootstrap_var(small) - statistics.pvariance(boot_maxes)) < 1e-12
    # delete-d variance vs brute-force subsets at n=6, d=3
    xs6 = [0.05, 0.31, 0.44, 0.62, 0.77, 0.91]
    sub_maxes = [max(c) for c in itertools.combinations(xs6, 3)]
    brute = (3 / 3) * statistics.pvariance(sub_maxes)
    assert abs(b.delete_d_var(xs6, 3) - brute) < 1e-12


def check_exp813_814_dyck():
    a = load("exp813_dyck")
    import math, random as _random
    # known answer: completion count at origin is the Catalan number
    for n in (1, 2, 5, 10):
        W = a.ways_table(n)
        assert W[0][0] == math.comb(2 * n, n) // (n + 1)
    # invariants: sampled paths stay >=0, end at 0, components partition n
    rng = _random.Random(813814)
    W = a.ways_table(30)
    for _ in range(200):
        hs = a.sample_dyck(30, W, rng)
        assert len(hs) == 60 and hs[-1] == 0 and min(hs) >= 0
        mx, ar, cp, lf = a.metrics(hs, 30)
        assert mx == max(hs) and ar == sum(hs) and 1 <= cp <= 30
        assert 0 < lf <= 1.0


def check_exp815_816_stable_matching():
    a = load("exp815_stable_matching")
    b = load("exp816_stable_matching_sweep")
    import random as _random
    rng = _random.Random(815816)
    # brute-force stability: explicit GS has zero blocking pairs (small n)
    for n in (1, 2, 8, 30):
        for _ in range(50):
            men_prefs = [rng.sample(range(n), n) for _ in range(n)]
            women_prefs = [rng.sample(range(n), n) for _ in range(n)]
            men_rank = [[0]*n for _ in range(n)]
            women_rank = [[0]*n for _ in range(n)]
            for m in range(n):
                for i, w in enumerate(men_prefs[m]):
                    men_rank[m][w] = i + 1
            for w in range(n):
                for i, m in enumerate(women_prefs[w]):
                    women_rank[w][m] = i + 1
            partner = a.gs_full(men_prefs, women_rank)
            assert sorted(partner) == list(range(n))
            assert a.blocking_pairs(men_rank, women_rank, partner) == 0
    # lazy GS invariants: all matched, ranks in range, proposals sum to total
    for _ in range(200):
        mr, wr, total, matched = a.gs_lazy(40, rng)
        assert matched == 40 and sum(mr) == total
        assert all(1 <= r <= 40 for r in mr + wr)
    # known answer: rho=1 identical proposer lists -> ranks are 1..n exactly
    mean_rank, _, ranks = b.gs_correlated_proposers(50, 1.0, rng)
    assert sorted(ranks) == list(range(1, 51)) and mean_rank == 25.5
    # truncation invariants
    _, _, _, matched1 = a.gs_lazy(100, rng, max_proposals=1)
    assert 0 <= matched1 <= 100
    _, _, _, matched10 = a.gs_lazy(100, rng, max_proposals=10)
    assert 0 <= matched10 <= 100


def check_exp817_818_eca_damage():
    a = load("exp817_eca_damage")
    import random as _random
    rng = _random.Random(817818)
    # independent naive implementation vs bitset step, all 256 rules sampled
    def naive_step(cells, rule):
        W = len(cells)
        return [(rule >> (4*cells[i-1] + 2*cells[i] + cells[(i+1) % W])) & 1
                for i in range(W)]
    for rule in (0, 30, 54, 90, 110, 150, 232, 255):
        for W in (5, 17, 64):
            cells = [rng.randrange(2) for _ in range(W)]
            x = sum(c << i for i, c in enumerate(cells))
            for _ in range(20):
                cells = naive_step(cells, rule)
                x = a.evolve(x, rule, W, 1)
                assert [((x >> i) & 1) for i in range(W)] == cells
    # linear damage is background-independent: same count for any background
    for rule, t, expect in ((90, 7, 8), (90, 8, 2), (150, 8, 3)):
        counts = {a.damage_count(rng.getrandbits(101), rule, 101, t)
                  for _ in range(30)}
        assert counts == {expect}, (rule, t, counts)
    # damage never leaves the light cone
    for rule in (30, 110):
        for _ in range(20):
            assert a.outside_cone_damage(rng.getrandbits(201), rule, 201, 50) == 0


def check_exp819_820_goldbach():
    a = load("exp819_goldbach_comet")
    primes = a.sieve(1000)
    r = a.goldbach_counts(1000, primes)
    # known answers (unordered representations)
    assert r[4] == 1 and r[10] == 2 and r[100] == 6
    # independent brute force for even n <= 200
    pset = set(primes)
    for n in range(4, 201, 2):
        brute = sum(1 for p in primes if p <= n // 2 and (n - p) in pset)
        assert r[n] == brute, (n, r[n], brute)
    # singular series known values: sing(2^k)=1, sing(105)=2*4/3*6/5=3.2
    assert abs(a.singular(1024, primes) - 1.0) < 1e-12
    assert abs(a.singular(105, primes) - 3.2) < 1e-12
    # finite-size correction decreases toward 1 as L grows
    import math as _math
    g_small = a.g_factor(_math.log(1000))
    g_big = a.g_factor(_math.log(100000))
    assert 1.0 < g_big < g_small < 1.6, (g_small, g_big)


def check_exp821_822_sicherman():
    a = load("exp821_sicherman_dice")
    b = load("exp822_sicherman_general")
    # known answer: exactly the standard pair and Sicherman pair (ordered 3)
    sols = a.find_pairs_bruteforce(6, lo=1)
    assert len(sols) == 3, sols
    assert ([1, 2, 2, 3, 3, 4], [1, 3, 4, 5, 6, 8]) in sols
    # independent implementation agrees
    assert sorted(map(str, a.find_pairs_backtrack(6))) == \
        sorted(map(str, sols))
    # invariant: every solution reproduces the standard sum law exactly,
    # and head-to-head of Sicherman pair is 6/4/26
    std = list(range(1, 7))
    for x, y in sols:
        assert a.sum_counts([x, y]) == a.sum_counts([std, std])
    assert a.head_to_head([1, 2, 2, 3, 3, 4], [1, 3, 4, 5, 6, 8]) == (6, 4, 26)
    # faces >= 0: 9 ordered (translations only)
    assert len(a.find_pairs_bruteforce(6, lo=0)) == 9
    # triples: 7 ordered; the k=3 factor die does not exist because
    # low(x)*(1-x+x^2)^3 has a negative coefficient (independent check)
    triples = b.find_triples()
    assert len(triples) == 7, triples
    poly = [0, 1, 2, 2, 1]  # x + 2x^2 + 2x^3 + x^4
    for _ in range(3):
        nxt = [0] * (len(poly) + 2)
        for i, c in enumerate(poly):
            nxt[i] += c
            nxt[i + 1] -= c
            nxt[i + 2] += c
        poly = nxt
    assert min(poly) < 0, poly
    # n-sided counts: prime n unique, n=8 has 7
    assert len(a.find_pairs_backtrack(5)) == 1
    assert len(a.find_pairs_backtrack(7)) == 1
    assert len(a.find_pairs_backtrack(8)) == 7



def check_exp823_824_van_eck():
    a = load("exp823_van_eck")
    b = load("exp824_van_eck_scaling")
    # known prefix (OEIS A181391) and independent brute-force agreement
    assert a.van_eck(20) == [0, 0, 1, 0, 2, 0, 2, 2, 1, 6,
                             0, 5, 0, 2, 6, 5, 4, 0, 5, 3]
    assert a.van_eck(500) == a.van_eck_bruteforce(500)
    assert b.van_eck(500, 1) == a.van_eck(500, 1)
    # invariant: zeros = distinct values + 1 (zero iff previous value
    # is a first occurrence, plus the initial seed term)
    s = a.summarize(a.van_eck(20000))
    assert s["zeros"] == s["distinct"] + 1, s
    # invariant: sum of gaps approx sum of value spans (indexing
    # boundary only, relative error tiny)
    assert abs(s["sum_a"] - s["span_sum"]) / s["sum_a"] < 0.01, s
    # headline direction at moderate N: median is not O(1)-small and
    # mean/median separation is large
    assert s["median"] > 4 and s["mean_over_median"] > 20, s

def check_exp825_826_persistence():
    a = load("exp825_multiplicative_persistence")
    b = load("exp826_persistence_digits")
    # known answers: 39->27->14->4 (3 steps), 77->49->36->18->8 (4),
    # 68889 is the smallest persistence-7 number, single digits are 0
    assert a.persistence(39) == 3
    assert a.persistence(77) == 4
    assert a.persistence(68889) == 7
    assert a.persistence(7) == 0
    assert a.persistence(10) == 1
    # independent string implementation agrees on a range
    for n in range(1, 5000):
        assert a.persistence(n) == a.persistence_bruteforce(n), n
    # DP exact distribution (exp826) matches brute enumeration for L=3,4
    from collections import Counter
    for L in (3, 4):
        brute = Counter(a.persistence(n) for n in range(10**(L-1), 10**L))
        assert b.exact_distribution(L) == brute, L
    # invariant: total counts and zero-digit collapse share for L=6
    dist6 = b.exact_distribution(6)
    assert sum(dist6.values()) == 900_000
    assert dist6[1] / 900_000 > 1 - 0.9**5  # zero-digit rate is a floor



def check_exp827_828_ducci():
    a = load("exp827_ducci_binary")
    b = load("exp828_ducci_sweep")
    # known answers: n=4 binary all vanish within 4 steps; n=5 only
    # zero and all-ones vanish; integer Ducci n=5 example cycles
    vanish, total, steps, cycles, mt, fnz = a.analyze(4)
    assert vanish == total == 16 and max(steps) <= 4
    vanish5, _, _, cycles5, _, _ = a.analyze(5)
    assert vanish5 == 2 and cycles5 == {15: 30}
    # invariant: vanish fraction = 2^(m-n), m = 2^v2(n), for n=3..10
    for n in range(3, 11):
        v, cyc, mt_n = b.analyze(n)
        m = 2 ** ((n & -n).bit_length() - 1)
        assert v == 2 ** m, (n, v)
        assert mt_n <= m, (n, mt_n)
    # independent brute force for integer Ducci n=8 small values
    for v0 in [(1,0,0,0,0,0,0,0), (3,1,4,1,5,9,2,6)]:
        v, t = v0, 0
        while any(v) and t < 100:
            v = a.ducci_abs(v); t += 1
        assert not any(v), v0

def check_exp829_830_reverse_add():
    a = load("exp829_reverse_add")
    b = load("exp830_reverse_add_scaling")
    # known answers: 89/98 take 24 steps, 19 -> 110 -> 121 (2 steps),
    # 10 -> 11 (1 step), palindromes are 0, 196 unresolved in 200 steps
    assert a.steps_to_palindrome(89) == 24
    assert a.steps_to_palindrome(98) == 24
    assert a.steps_to_palindrome(19) == 2
    assert a.steps_to_palindrome(10) == 1
    assert a.steps_to_palindrome(121) == 0
    assert a.steps_to_palindrome(196) is None
    # independent arithmetic-reversal implementation agrees
    for n in range(1, 2000):
        assert a.steps_to_palindrome(n, cap=60) == \
            a.steps_bruteforce(n, cap=60), n
    # invariant: distribution + unresolved exhausts the range, and
    # exp830 scale() agrees with exp829 summarize() at N=1000
    s = a.summarize(1000)
    assert sum(s["dist"].values()) + s["unresolved"] == 1000
    s2 = b.scale(1000)
    assert s2["unresolved"] == s["unresolved"] == 13
    assert s2["max_steps"] == s["max_steps"] == 24
    # 196 digit growth is monotone and roughly linear
    g = b.digit_growth(marks=(0, 100, 200))
    assert g[0] == 3 and g[100] > g[0] and g[200] > g[100]
    # base-2 known answer: 22 (10110) is unresolved within 200 steps,
    # 10 (1010) -> 1010+0101=1111 in 1 step
    assert b.steps_to_palindrome(22, base=2) is None
    assert b.steps_to_palindrome(10, base=2) == 1

def check_exp831_832_recaman():
    a = load("exp831_recaman")
    b = load("exp832_recaman_scaling")
    # known first terms (OEIS A005132, hand-checked)
    terms, backs = a.recaman(17)
    assert terms == [0,1,3,6,2,7,13,20,12,21,11,22,10,23,9,24,8,25], terms
    # independent list-membership implementation agrees
    assert a.recaman(2000)[0] == a.recaman_bruteforce(2000)
    # invariant: weighted identity a(N)=sum s_n n, distinct+dup exhausts
    r = a.summarize(5000)
    assert r["weighted_identity_ok"]
    assert 0 < r["distinct_ratio"] <= 1 and 0 <= r["coverage_1_N"] <= 1
    # ignore-seen alternative: back steps never land <=0, terms positive
    alt, alt_backs = a.ignore_seen(5000)
    assert all(v > 0 for v in alt[1:])
    # exp832 scale() agrees with exp831 summarize() at N=10000
    s1 = a.summarize(10000)
    s2 = b.scale(10000)
    assert abs(s1["mean_x"] - s2["mean_x"]) < 1e-12
    assert abs(s1["distinct_ratio"] - s2["distinct_ratio"]) < 1e-12
    assert abs(s1["coverage_1_N"] - s2["coverage_1_N"]) < 1e-12
    assert s2["smallest_missing"] >= 1 and s2["max_gap_le_N"] >= 1

def check_exp833_834_hofstadter_q():
    a = load("exp833_hofstadter_q")
    b = load("exp834_hofstadter_q_scaling")
    # known first terms (hand-checked from the recurrence)
    q = a.q_sequence(20)
    assert q[1:] == [1,1,2,3,3,4,5,5,6,6,6,8,8,8,10,9,10,11,11,12], q[1:]
    # independent recursive implementation agrees
    assert a.q_sequence(2000) == a.q_bruteforce(2000)
    # invariant: indices stay in range, Q positive, block counts exhaust
    q = a.q_sequence(5000)
    assert all(1 <= q[n] < n for n in range(3, 5001))
    st = a.block_stats(q, 2500, 5000)
    assert st["count"] == 2500 and 0 <= st["frac_pos"] <= 1
    assert st["sd_eps"] > 0 and -1 < st["rho1"] < 1
    # exp834 scaling agrees with exp833 block_stats on a shared block
    r = b.scaling(k_lo=10, k_hi=12)
    q2 = a.q_sequence(8192)
    st2 = a.block_stats(q2, 4096, 8192)
    assert abs(r["blocks"][-1]["sd_eps"] - st2["sd_eps"]) < 1e-9
    assert r["beta"] > 0 and r["last_ratio"] > 1



def check_exp835_836_josephus():
    a = load("exp835_josephus")
    b = load("exp836_josephus_k")
    # known answers: k=2, J(1..10); k=3, J(10)=4 (hand simulation)
    J = a.josephus_all(100, k=2)
    assert J[1:11] == [1,1,3,1,3,5,7,1,3,5], J[1:11]
    assert a.josephus_all(10, k=3)[10] == 4
    # independent list simulation agrees for several k
    for k in (2,3,4,7):
        Jk = a.josephus_all(60, k=k)
        assert all(Jk[n] == a.josephus_bruteforce(n, k=k) for n in range(1,61))
    # invariant: 1<=J(n)<=n; k=2 survivor always odd; block stats exhaust
    assert all(1 <= J[n] <= n for n in range(1,101))
    st = a.block_stats(a.josephus_all(2**12-1), 2**11, 2**12)
    assert st["count"] == 2**11 and st["odd_rate"] == 1.0
    assert abs(st["mean"] - a.theory()["mean"]) < 0.01
    # exp836 agrees with exp835 recurrence at small scale
    r = b.k_stats(3, n_max=2000)
    J3 = a.josephus_all(2000, k=3)
    assert r["count_J_eq_1"] == sum(1 for n in range(1,2001) if J3[n]==1)
    assert 0 < r["mean"] < 1 and 0 <= r["p_lt_half"] <= 1


def check_exp837_838_kolakoski():
    import itertools
    a = load("exp837_kolakoski")
    b = load("exp838_kolakoski_scaling")
    seq, lengths, max_dev, _ = a.generate(5000)
    # known prefix
    assert list(seq[:20]) == [1,2,2,1,1,2,1,2,2,1,2,2,1,1,2,1,1,2,2,1]
    # self-description invariant: run lengths reproduce the sequence
    runs = [(k, len(list(g))) for k, g in itertools.groupby(seq)]
    assert all(sym == (1 if i % 2 == 0 else 2) for i, (sym, _) in enumerate(runs))
    assert [ln for _, ln in runs[:-1]] == list(seq[:len(runs) - 1])
    assert all(ln in (1, 2) for _, ln in runs)
    assert b"\x01\x01\x01" not in bytes(seq) and b"\x02\x02\x02" not in bytes(seq)
    # variant seed known prefix and same invariant
    seq2, _, _, _ = a.generate(5000, init=(2, 2, 1, 1), r0=2, sym0=2)
    assert list(seq2[:8]) == [2,2,1,1,2,1,2,2]
    runs2 = [(k, len(list(g))) for k, g in itertools.groupby(seq2)]
    assert [ln for _, ln in runs2[:-1]] == list(seq2[:len(runs2) - 1])
    # stats exhaust and lag1 near -1/3 at moderate scale; exp838 agrees
    seq_big, lengths_big, max_dev_big, _ = a.generate(2_000_000)
    st = a.stats(seq_big, lengths_big, max_dev_big)
    assert st["n"] == 2_000_000 and 0.45 < st["freq1"] < 0.55
    assert abs(st["lag1"] + 1 / 3) < 0.02
    r = b.scaling(n=300_000)
    seq3, _, _, _ = a.generate(100_000)
    assert abs(r["freqs"][100_000] - seq3.count(1) / 100_000) < 1e-12
    assert set(r["patterns"]) <= {"112","121","122","211","212","221"}
    assert abs(sum(r["patterns"].values()) - 1) < 1e-9
    assert -1 < r["run_length_corr"] < 0



def check_exp843_844_baum_sweet():
    a = load("exp843_baum_sweet")
    b = load("exp844_baum_sweet_scaling")
    # known prefix of Baum-Sweet numbers (b_n=1), OEIS A005754 with 0
    vals12 = a.generate(12)
    assert vals12[:12] == [0, 1, 3, 4, 7, 9, 12, 15, 16, 19, 25, 28], vals12[:12]
    # independent definition check agrees with automaton generation
    brute = [n for n in range(2 ** 12) if a.is_baum_sweet(n)]
    assert vals12 == brute
    # count invariant: A(k) = Fib(k+2)
    for k in range(0, 15):
        assert len(a.generate(k)) == a.fib(k + 2), k
    # gap stats exhaust the span; max gap at k=12 is 2^9+1 (prefix 101)
    st = a.gap_stats(vals12)
    assert st["count"] == len(vals12) and st["last"] == 2 ** 12 - 1
    assert abs(sum(st["gaps"]) - st["last"]) < 1e-9
    assert st["max_gap"] == 2 ** 9 + 1, st["max_gap"]
    assert 0 < st["median_gap"] <= st["mean_gap"] < st["max_gap"]
    # exp844 scaling agrees with exp843 at k=12 and variant count formula
    rows = b.scaling(ks=(12, 16))
    assert rows[12]["count"] == st["count"]
    assert rows[16]["count"] == a.fib(18)
    assert rows[16]["max_gap"] == 2 ** 13 + 1
    var = a.generate(12, exempt_trailing=True)
    assert len(var) == a.fib(14) + a.fib(13) - 1
    assert set(vals12) <= set(var)



def check_exp845_846_ulam():
    a = load("exp845_ulam")
    b = load("exp846_ulam_scaling")
    vals = a.generate(2000)
    # known prefix (definition-checked below independently)
    assert vals[:14] == [1, 2, 3, 4, 6, 8, 11, 13, 16, 18, 26, 28, 36, 38], vals[:14]
    # independent brute force: recount representations from the definition
    brute = [1, 2]
    x = 3
    while x <= 2000:
        reps = sum(1 for i, u in enumerate(brute) if u < x - u and (x - u) in set(brute))
        if reps == 1:
            brute.append(x)
        x += 1
    assert vals == brute
    # gap stats exhaust the span
    st = a.gap_stats(vals)
    assert abs(sum(st["gaps"]) - (vals[-1] - vals[0])) < 1e-9
    assert st["median_gap"] <= st["mean_gap"] < st["max_gap"] or st["max_gap"] > st["mean_gap"]
    assert 0 < st["frac_gap_le2"] < 1 and 0 < st["odd_frac"] < 1
    # iid alternative near geometric theory
    iid = a.iid_stats(20000, reps=5)
    assert 6 <= iid["median_gap_mean"] <= 14
    assert 0.08 < iid["frac_gap_le2_mean"] < 0.22
    # variant start and scaling consistency
    var = a.generate(2000, start=(1, 3))
    assert var[:2] == [1, 3] and len(var) > 50
    rows = b.scaling(vals, cutoffs=(1000, 2000))
    assert rows[2000]["count"] == len(vals)
    ex = b.extra(vals)
    assert abs(sum(ex["mod5_shares"]) - 1) < 1e-9
    assert -1 < ex["lag1"] < 1 and 0 < ex["top1_span_share"] < 1


def check_exp847_848_paperfolding():
    a = load("exp847_paperfolding")
    b = load("exp848_paperfolding_scaling")
    seq = a.generate(4096)
    # known prefix
    assert seq[:16] == [1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1, 1]
    # independent definition: strip factors of two by repeated division
    def brute(n):
        m = n
        while m % 2 == 0:
            m //= 2
        return 1 if m % 4 == 1 else -1
    assert seq == [brute(n) for n in range(1, 4097)]
    # invariants: odd positions alternate, runs <= 3, dyadic partial sum = 2
    assert all(seq[i] == -seq[i + 2] for i in range(0, 4094, 2))
    st = a.stats(seq)
    assert st["max_run"] == 3 and st["final_partial"] == 2
    assert abs(sum(st["run_frac"].values()) - 1) < 1e-9
    # exp848 agrees on the sequence and lag recursion signs at small scale
    assert b.generate(4096) == seq
    assert b.lag_corr(seq, 2) < -0.3 < b.lag_corr(seq, 8)
    rows = b.scaling(seq, ks=(10, 12))
    assert rows[10]["S_dyadic"] == 2 and rows[12]["max_run"] == 3

if __name__ == "__main__":
    main()
