"""exp623: Condorcet cycle probability -- impartial culture vs spatial voting.

3 candidates. Pairwise margin signs per voter (s_AB, s_BC, s_CA).
Large-n cycle probability is the trivariate-normal orthant probability
determined by the sign-correlation matrix:
    P = 2 * (1/8 + sum(arcsin(rho_ij)) / (4 pi))
IC: rho = -1/3 each -> 0.08774 (Guilbaud). Independent signs: rho=0 -> 0.25.
2D isotropic spatial (equilateral candidates): voter angle uniform, the six
ranking sectors have equal probability, so the profile distribution is
exactly IC. 1D spatial: single-peaked, cycle exactly 0.
Anisotropic (x stretched by s): sign correlations from
rho_sign = (2/pi) arcsin(rho_linear) on the bisector normals.
"""
import math

import numpy as np

CANDS = np.array([[1.0, 0.0],
                  [-0.5, math.sqrt(3) / 2],
                  [-0.5, -math.sqrt(3) / 2]])


def orthant_cycle(rhos):
    return 2.0 * (0.125 + sum(math.asin(r) for r in rhos) / (4 * math.pi))


def sign_rhos_stretch(s):
    normals = [CANDS[0] - CANDS[1], CANDS[1] - CANDS[2], CANDS[2] - CANDS[0]]
    d = np.array([s * s, 1.0])

    def cov(u, v):
        return float(np.sum(u * v * d))

    rhos = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        rl = cov(normals[i], normals[j]) / math.sqrt(
            cov(normals[i], normals[i]) * cov(normals[j], normals[j]))
        rhos.append(2 / math.pi * math.asin(rl))
    return rhos


def cycle_rate(margins):
    """margins: (reps, 3) array -> fraction all>0 or all<0."""
    return float(np.mean(np.all(margins > 0, axis=1) |
                         np.all(margins < 0, axis=1)))


# sign patterns of the 6 rankings (best->worst permutations of 0,1,2)
ORDER_SIGNS = np.array([[1, 1, -1], [1, -1, -1], [-1, 1, -1],
                        [-1, 1, 1], [1, -1, 1], [-1, -1, 1]], dtype=float)


def ic_margins(n, reps, rng):
    counts = rng.multinomial(n, [1 / 6] * 6, size=reps)
    return counts @ ORDER_SIGNS


def spatial_margins(n, reps, rng, stretch=1.0, dist="gauss", cands=CANDS,
                    chunk=2000):
    out = []
    done = 0
    while done < reps:
        r = min(chunk, reps - done)
        if dist == "gauss":
            x = rng.standard_normal((r, n, 2))
        elif dist == "disc":
            ang = rng.uniform(0, 2 * math.pi, (r, n))
            rad = np.sqrt(rng.uniform(0, 1, (r, n)))
            x = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
        else:
            raise ValueError(dist)
        x[..., 0] *= stretch
        # distance to each candidate (works for unequal candidate radii too)
        d2 = np.sum((x[:, :, None, :] - cands[None, None, :, :]) ** 2, axis=-1)
        s = np.stack([np.sign(d2[..., 1] - d2[..., 0]),
                      np.sign(d2[..., 2] - d2[..., 1]),
                      np.sign(d2[..., 0] - d2[..., 2])], axis=-1)
        out.append(s.sum(axis=1))
        done += r
    return np.concatenate(out)


def onedim_margins(n, reps, rng, chunk=2000):
    cands = np.array([0.25, 0.5, 0.75])
    out = []
    done = 0
    while done < reps:
        r = min(chunk, reps - done)
        x = rng.uniform(0, 1, (r, n, 1))
        d = np.abs(x - cands[None, None, :])
        s = np.stack([np.sign(d[..., 1] - d[..., 0]),
                      np.sign(d[..., 2] - d[..., 1]),
                      np.sign(d[..., 0] - d[..., 2])], axis=-1)
        out.append(s.sum(axis=1))
        done += r
    return np.concatenate(out)


def indep_margins(n, reps, rng):
    return 2 * rng.binomial(n, 0.5, size=(reps, 3)) - n


def main():
    n, reps = 1001, 40000
    rng = np.random.default_rng(20261231)
    print(f"n={n} reps={reps} SE~{math.sqrt(0.088*0.912/reps):.4f}")
    m = ic_margins(n, reps, rng)
    print(f"IC            cycle={cycle_rate(m):.4f} theory=0.0877")
    print(f"IC |margin|/n mean={np.mean(np.abs(m))/n:.4f} "
          f"median={np.median(np.abs(m))/n:.4f} theory 0.0252/0.0213")
    m = spatial_margins(n, reps, rng, stretch=1.0)
    print(f"2D isotropic  cycle={cycle_rate(m):.4f} theory=0.0877 (exact IC)")
    m = spatial_margins(n, reps, rng, stretch=3.0)
    rhos = sign_rhos_stretch(3.0)
    print(f"2D stretch3   cycle={cycle_rate(m):.4f} "
          f"theory={orthant_cycle(rhos):.4f} rhos={[round(r,3) for r in rhos]}")
    m = onedim_margins(n, reps, rng)
    print(f"1D spatial    cycle={cycle_rate(m):.4f} theory=0 exactly")
    m = indep_margins(n, reps, rng)
    print(f"indep signs   cycle={cycle_rate(m):.4f} theory=0.2500")


if __name__ == "__main__":
    main()
