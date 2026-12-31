#!/usr/bin/env python3
"""exp631: transfer H x B -- bus bunching as reinforcement + size bias.

Ring route, length L=100, S=20 stops, N buses, speed 1, no overtaking.
Dwell at a stop = beta * (time since previous bus departed that stop):
a delayed bus finds more waiting passengers, dwells longer, delays more;
the follower dwells less and catches up. Equal spacing is the fixed point
H = L / (N - S*beta); linearised delay map d_i' = (1+beta) d_i - beta d_{i-1}
has |1 + beta (1 - e^{-iq})| > 1 for every q != 0, so it is unstable.
Passenger mean wait = E[h^2] / (2 E[h]) (size-biased headway).
Alternative mechanism: fixed dwell beta*H (delay preserved, not amplified).
"""
import math
import random
import statistics

L = 100.0
S = 20
STOP_SPACING = L / S
MIN_GAP = 0.5
DT = 0.001  # dwell differences beta*delta_h must exceed DT or perturbations quantise away


def ideal_headway(n, beta):
    return L / (n - S * beta)


def simulate(n=10, beta=0.03, delta=1.0, t_max=1500.0, fixed_dwell=False,
             alpha=0.0, noise_sigma_v=0.0, seed=0, window=300.0):
    """alpha: headway holding, extra dwell alpha*max(0, H-h)."""
    rng = random.Random(seed)
    H = ideal_headway(n, beta)
    # bus 0 is front-most; positions decreasing with index, offset mid-segment
    # unwrapped positions (grow past L); circular order = index order
    x = [(n - 1 - i) * (L / n) + STOP_SPACING / 2 for i in range(n)]
    mid = n // 2
    x[mid] -= delta
    dwell_timer = [0.0] * n
    speed = [1.0] * n
    # next stop position (unwrapped target relative to current segment)
    def next_stop(pos):
        k = math.floor(pos / STOP_SPACING) + 1
        return k * STOP_SPACING, k % S
    nxt = [next_stop(x[i]) for i in range(n)]
    last_departure = [-H + STOP_SPACING / 2] * S
    headways_window = []
    bunch_time = None
    t = 0.0
    steps = int(t_max / DT)
    for _ in range(steps):
        t += DT
        # spatial gaps: gap[i] = distance from bus i to its leader
        gaps = [x[n - 1] + L - x[0]] + [x[i - 1] - x[i] for i in range(1, n)]
        if bunch_time is None and min(gaps) < 1.0:
            bunch_time = t
        for i in range(n):
            if dwell_timer[i] > 0:
                dwell_timer[i] -= DT
                if dwell_timer[i] <= 0:
                    stop_idx = nxt[i][1]
                    if t >= t_max - window and last_departure[stop_idx] > -H:
                        headways_window.append(t - last_departure[stop_idx])
                    last_departure[stop_idx] = t
                    nxt[i] = next_stop(x[i])
                    if noise_sigma_v:
                        speed[i] = max(0.5, 1.0 + rng.gauss(0, noise_sigma_v))
                continue
            # move, capped by leader gap
            leader_gap = gaps[i]
            move = speed[i] * DT
            if leader_gap - move < MIN_GAP:
                move = max(0.0, leader_gap - MIN_GAP)
            stop_pos, stop_idx = nxt[i]
            dist_to_stop = stop_pos - x[i]
            if dist_to_stop <= move:  # leader dwelling at this stop keeps follower MIN_GAP behind, so reaching it implies leader departed
                # arrive at stop
                x[i] = stop_pos
                h = t - last_departure[stop_idx]  # passenger accumulation time
                if fixed_dwell:
                    dwell = beta * H
                else:
                    dwell = beta * h + alpha * max(0.0, H - h)
                dwell_timer[i] = max(dwell, DT)
            else:
                x[i] += move
    gaps = [x[n - 1] + L - x[0]] + [x[i - 1] - x[i] for i in range(1, n)]
    mean_gap = statistics.mean(gaps)
    cv = statistics.pstdev(gaps) / mean_gap if mean_gap else 0.0
    if headways_window:
        mh = statistics.mean(headways_window)
        wait = sum(h * h for h in headways_window) / (2 * sum(headways_window))
        med_h = statistics.median(headways_window)
    else:
        mh = wait = med_h = float("nan")
    return {
        "H": H, "bunch_time": bunch_time, "gaps": gaps, "cv": cv,
        "min_gap": min(gaps), "max_gap_share": max(gaps) / L,
        "mean_headway": mh, "median_headway": med_h,
        "wait": wait, "wait_ratio": wait / (H / 2),
        "n_headways": len(headways_window),
    }


def fmt(name, r):
    bt = f"{r['bunch_time']:.0f}" if r["bunch_time"] is not None else "none"
    print(f"{name}: bunch_t={bt} CV={r['cv']:.3f} min_gap={r['min_gap']:.2f} "
          f"max_share={r['max_gap_share']:.3f} mean_h={r['mean_headway']:.2f} "
          f"median_h={r['median_headway']:.2f} wait={r['wait']:.2f} "
          f"wait_ratio={r['wait_ratio']:.2f} H={r['H']:.2f} n_h={r['n_headways']}")


def main():
    base = simulate()
    fmt("base beta0.03 delta1", base)
    fmt("fixed_dwell alt", simulate(fixed_dwell=True))
    slow = simulate(beta=0.015)
    fmt("beta0.015", slow)
    if base["bunch_time"] and slow["bunch_time"]:
        print(f"bunch_time ratio beta0.015/0.03 = {slow['bunch_time']/base['bunch_time']:.3f}")
    # robustness: travel noise, sigma_v=0.02 -> ~0.1 time sd per segment
    times = []
    for seed in range(10):
        r = simulate(noise_sigma_v=0.02, seed=seed, t_max=800.0)
        times.append(r["bunch_time"])
        fmt(f"noise seed{seed}", r)
    done = [v for v in times if v is not None]
    print(f"noise: bunched {len(done)}/10 by t=800, "
          f"median bunch_t={statistics.median(done) if done else float('nan'):.0f}")


if __name__ == "__main__":
    main()
