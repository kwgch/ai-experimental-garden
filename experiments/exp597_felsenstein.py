#!/usr/bin/env python3
"""exp597: Felsenstein zone -- parsimony is inconsistent under long-branch
attraction, corrected-distance NJ is consistent but noise-amplified.

True tree ((A,B),(C,D)), binary symmetric (Cavender-Farris-Neyman) model.
Long terminal branches to A and C (flip prob p), short to B and D (q),
internal branch flip prob r.  With a=1-2p, b=1-2q, c=1-2r the informative
site-pattern probabilities have closed forms

  P_true  = (1/8)[1 + 2ab - c(a+b)^2 + a^2 b^2]
  P_wrong = (1/8)[1 - 2ab + c(a-b)^2 + a^2 b^2]   (A,C grouped)
  P_third = (1/8)[1 + 2abc - 2ab - c(a^2+b^2) + a^2 b^2]
  P_wrong - P_true = (1/4)[c(a^2+b^2) - 2ab]

so parsimony picks the wrong tree with probability -> 1 as sequence length
L grows whenever c(a^2+b^2) > 2ab.  JC-style corrected distances
d = -0.5 ln(1-2 p_hat) restore the true four-point ordering in expectation,
but the gradient 1/(1-2p) blows up near saturation (p_AC = 0.428), so NJ
converges slowly.  Predictions 4047-4058 recorded before running.
"""
import itertools
import math
import random
import statistics
import sys

PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]  # AB CD AC BD AD BC


def closed_form(p, q, r):
    a, b, c = 1 - 2 * p, 1 - 2 * q, 1 - 2 * r
    pt = (1 + 2 * a * b - c * (a + b) ** 2 + a * a * b * b) / 8
    pw = (1 - 2 * a * b + c * (a - b) ** 2 + a * a * b * b) / 8
    p3 = (1 + 2 * a * b * c - 2 * a * b - c * (a * a + b * b) + a * a * b * b) / 8
    return pt, pw, p3


def exact_patterns(p, q, r):
    """Enumerate internal states and leaf flips; return pattern dict."""
    pat = {}
    for u in (0, 1):
        for fr in (0, 1):
            v = u ^ fr
            pr = 0.5 * (r if fr else 1 - r)
            for flips in itertools.product((0, 1), repeat=4):
                pp = pr
                for f, prb in zip(flips, (p, q, p, q)):
                    pp *= prb if f else 1 - prb
                leaves = (u ^ flips[0], u ^ flips[1], v ^ flips[2], v ^ flips[3])
                pat[leaves] = pat.get(leaves, 0.0) + pp
    return pat


def informative(pat):
    def P(a, b, c, d):
        return pat.get((a, b, c, d), 0.0) + pat.get((1 - a, 1 - b, 1 - c, 1 - d), 0.0)
    return P(1, 1, 0, 0), P(1, 0, 1, 0), P(1, 0, 0, 1)


def simulate(p, q, r, L, reps, seed):
    rng = random.Random(seed)
    rand = rng.random
    pars_wrong = pars_true = pars_tie = 0
    nj_true = nj_wrong = unc_wrong = 0
    margins = []
    tot_true = tot_wrong = tot_third = 0
    for _ in range(reps):
        ct = cw = c3 = 0
        pair_counts = [0] * 6
        for _ in range(L):
            u = 1 if rand() < 0.5 else 0
            v = u ^ (1 if rand() < r else 0)
            A = u ^ (1 if rand() < p else 0)
            B = u ^ (1 if rand() < q else 0)
            C = v ^ (1 if rand() < p else 0)
            D = v ^ (1 if rand() < q else 0)
            if A == B and C == D and A != C:
                ct += 1
            elif A == C and B == D and A != B:
                cw += 1
            elif A == D and B == C and A != B:
                c3 += 1
            leaves = (A, B, C, D)
            for i, (x, y) in enumerate(PAIRS):
                if leaves[x] != leaves[y]:
                    pair_counts[i] += 1
        tot_true += ct
        tot_wrong += cw
        tot_third += c3
        margins.append(cw - ct)
        if cw > ct:
            pars_wrong += 1
        elif ct > cw:
            pars_true += 1
        else:
            pars_tie += 1
        phat = [c / L for c in pair_counts]
        unc_sums = [phat[0] + phat[1], phat[2] + phat[3], phat[4] + phat[5]]
        if unc_sums[1] < unc_sums[0] and unc_sums[1] < unc_sums[2]:
            unc_wrong += 1
        dist = [-0.5 * math.log(max(1e-12, 1 - 2 * min(ph, 0.499999))) for ph in phat]
        sums = [dist[0] + dist[1], dist[2] + dist[3], dist[4] + dist[5]]
        best = min(range(3), key=lambda i: sums[i])
        if best == 0:
            nj_true += 1
        elif best == 1:
            nj_wrong += 1
    sites = L * reps
    return {
        "pars_wrong": pars_wrong / reps,
        "pars_true": pars_true / reps,
        "pars_tie": pars_tie / reps,
        "nj_true": nj_true / reps,
        "nj_wrong": nj_wrong / reps,
        "unc_wrong": unc_wrong / reps,
        "margin_mean": statistics.mean(margins),
        "margin_median": statistics.median(margins),
        "margin_sd": statistics.pstdev(margins),
        "pt_freq": tot_true / sites,
        "pw_freq": tot_wrong / sites,
        "p3_freq": tot_third / sites,
        "reps": reps,
        "L": L,
    }


def show(label, res):
    se = math.sqrt(max(res["pars_wrong"] * (1 - res["pars_wrong"]), 1e-9) / res["reps"])
    print(f"{label}: L={res['L']} reps={res['reps']} "
          f"pars_wrong={res['pars_wrong']:.4f}(SE{se:.4f}) pars_true={res['pars_true']:.4f} "
          f"tie={res['pars_tie']:.4f} nj_true={res['nj_true']:.4f} nj_wrong={res['nj_wrong']:.4f} "
          f"unc_wrong={res['unc_wrong']:.4f} margin mean={res['margin_mean']:.3f} "
          f"median={res['margin_median']} sd={res['margin_sd']:.3f} "
          f"Pt={res['pt_freq']:.5f} Pw={res['pw_freq']:.5f} P3={res['p3_freq']:.5f}")


def main():
    smoke = "--smoke" in sys.argv
    scale = 10 if smoke else 1
    pt, pw, p3 = closed_form(0.30, 0.05, 0.05)
    print(f"exact closed form p0.30 q0.05 r0.05: Pt={pt:.6f} Pw={pw:.6f} P3={p3:.6f} "
          f"diff={pw-pt:.6f} wrong_share={pw/(pw+pt):.4f}")
    print("exact enumeration check:", [round(x, 6) for x in informative(exact_patterns(0.30, 0.05, 0.05))])
    for L, reps, seed in [(25, 4000, 59701), (100, 4000, 59702), (400, 2000, 59703), (1000, 1000, 59704)]:
        show("main p0.30", simulate(0.30, 0.05, 0.05, L, reps // scale, seed))
    show("equal-branch p=q=0.15", simulate(0.15, 0.15, 0.05, 400, 2000 // scale, 59705))
    show("robust r0.15", simulate(0.30, 0.05, 0.15, 400, 2000 // scale, 59706))


if __name__ == "__main__":
    main()
