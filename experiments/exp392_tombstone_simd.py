"""exp392: tombstone tax, Robin Hood occupancy invariance, SIMD group probing
(Uncertainty391, follow-up to exp389/351).

Table m=131072, insert 0.9m keys (linear probing), delete a random 0.2m of
them leaving tombstones: live load 0.7, total occupancy 0.9.
Unsuccessful search must scan past tombstones to an empty slot, so its cost
is set by total occupancy (mean probes 0.5(1+1/(1-a)^2)=50.5 at a=0.9),
not by live load (6.06 at a=0.7). Successful search distance was fixed at
insertion time. Inserting with tombstone reuse still scans to empty.
Robin Hood insertion with the same hash sequence occupies exactly the same
slot set as plain linear probing (only which key sits where changes), so
unsuccessful cost is identical query by query.
Alternative: SwissTable-style group probing, group=16 slots scanned as one
control-byte line, triangular jumps between groups. Naive unsuccessful
groups = 1/(1-a^16) = 1.227 at a=0.9.
Centre check: m, loads, reps explicit; mean/median separated (cluster tail).
"""
import math, os, random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))
EMPTY, LIVE, TOMB = 0, 1, 2

def build_linear(hashes, m):
    occ = bytearray(m)
    pos_of = []
    for h in hashes:
        pos = h
        while occ[pos]:
            pos = (pos + 1) % m
        occ[pos] = LIVE
        pos_of.append(pos)
    return occ, pos_of

def build_robin_hood(hashes, m):
    """Return occupancy bytearray; keys carry their home hash for distance."""
    occ = bytearray(m)
    home = [0] * m
    for h in hashes:
        pos, cur_home, dist = h, h, 0
        while occ[pos]:
            other_dist = (pos - home[pos]) % m
            if other_dist < dist:  # steal from the richer (smaller dist) key
                home[pos], cur_home = cur_home, home[pos]
                dist = other_dist
            pos = (pos + 1) % m
            dist += 1
        occ[pos] = LIVE
        home[pos] = cur_home
    return occ

def scan_unsuccessful(state, m, starts):
    """Probes/lines to reach an empty slot; also first-tombstone stats."""
    probes, lines8, lines16, tomb_found, tomb_at = [], [], [], 0, []
    for h in starts:
        pos, p, first_tomb = h, 1, -1
        while state[pos] != EMPTY:
            if state[pos] == TOMB and first_tomb < 0:
                first_tomb = p
            pos = (pos + 1) % m
            p += 1
        probes.append(p)
        lines8.append(1 + ((h % 8) + p - 1) // 8)
        lines16.append(1 + ((h % 16) + p - 1) // 16)
        if first_tomb > 0:
            tomb_found += 1
            tomb_at.append(first_tomb)
    return probes, lines8, lines16, tomb_found / len(starts), \
        (mean(tomb_at) if tomb_at else float("nan"))

def successful_probes(hashes, pos_of, m, keep):
    return [((pos_of[i] - hashes[i]) % m) + 1 for i in keep]

def build_groups(hashes, m, group):
    """Swiss-style: hash to a group, triangular jumps between groups."""
    ngroups = m // group
    occ = bytearray(m)
    ins_groups = []
    for h in hashes:
        g = (h // group) % ngroups
        jump, visited = 1, 1
        while True:
            base = g * group
            slot = -1
            for s in range(base, base + group):
                if not occ[s]:
                    slot = s
                    break
            if slot >= 0:
                occ[slot] = LIVE
                break
            g = (g + jump) % ngroups
            jump += 1
            visited += 1
        ins_groups.append(visited)
    return occ, ins_groups

def group_unsuccessful(occ, m, group, starts):
    ngroups = m // group
    visited_all = []
    for h in starts:
        g = (h // group) % ngroups
        jump, visited = 1, 1
        while all(occ[g * group + s] for s in range(group)):
            g = (g + jump) % ngroups
            jump += 1
            visited += 1
        visited_all.append(visited)
    return visited_all

def run(m, reps, trials, seed0=392):
    n_total, n_tomb = int(0.9 * m), int(0.2 * m)
    agg = {k: [] for k in (
        "unsucc_p", "unsucc_med", "unsucc_l8", "unsucc_l16", "succ_p",
        "succ_l8", "clean_unsucc_p", "clean_unsucc_l8", "clean_succ_p",
        "tomb_frac", "tomb_at", "rh_occ_equal", "rh_unsucc_l8_equal",
        "g16_unsucc", "g16_succ", "g8_unsucc")}
    for rep in range(reps):
        rng = random.Random(seed0 * 1000 + rep)
        hashes = [rng.randrange(m) for _ in range(n_total)]
        occ, pos_of = build_linear(hashes, m)
        starts = [rng.randrange(m) for _ in range(trials)]
        # Robin Hood on the same hash sequence (pre-deletion occupancy)
        rh_occ = build_robin_hood(hashes, m)
        agg["rh_occ_equal"].append(1.0 if rh_occ == occ else 0.0)
        _, lin_l8, _, _, _ = scan_unsuccessful(occ, m, starts)
        _, rh_l8, _, _, _ = scan_unsuccessful(rh_occ, m, starts)
        agg["rh_unsucc_l8_equal"].append(1.0 if lin_l8 == rh_l8 else 0.0)
        # delete random keys -> tombstones; live load 0.7
        order = list(range(n_total))
        rng.shuffle(order)
        deleted, keep = order[:n_tomb], order[n_tomb:]
        state = bytearray(occ)
        for i in deleted:
            state[pos_of[i]] = TOMB
        p, l8, l16, tf, ta = scan_unsuccessful(state, m, starts)
        agg["unsucc_p"].append(mean(p)); agg["unsucc_med"].append(median(p))
        agg["unsucc_l8"].append(mean(l8)); agg["unsucc_l16"].append(mean(l16))
        agg["tomb_frac"].append(tf); agg["tomb_at"].append(ta)
        sp = successful_probes(hashes, pos_of, m, keep)
        agg["succ_p"].append(mean(sp))
        agg["succ_l8"].append(mean(
            1 + ((hashes[i] % 8) + ((pos_of[i] - hashes[i]) % m)) // 8
            for i in keep))
        # cleaned table: reinsert live keys only (load 0.7)
        clean_occ, clean_pos = build_linear([hashes[i] for i in keep], m)
        cp, cl8, _, _, _ = scan_unsuccessful(clean_occ, m, starts)
        agg["clean_unsucc_p"].append(mean(cp))
        agg["clean_unsucc_l8"].append(mean(cl8))
        agg["clean_succ_p"].append(mean(
            ((clean_pos[j] - hashes[keep[j]]) % m) + 1
            for j in range(len(keep))))
        # group probing at live load 0.9 (same hash sequence)
        for group, key_u, key_s in ((16, "g16_unsucc", "g16_succ"),
                                    (8, "g8_unsucc", None)):
            gocc, ins = build_groups(hashes, m, group)
            agg[key_u].append(mean(group_unsuccessful(gocc, m, group, starts)))
            if key_s:
                agg[key_s].append(mean(ins))
    for k, v in agg.items():
        print(f"m={m} reps={reps} {k}={mean(v):.4f}(rep_sd{pstdev(v):.4f})",
              flush=True)
    return agg

def main():
    reps = 6 if SCALE >= 0.5 else 2
    trials = 8000 if SCALE >= 0.5 else 2000
    m = 131072 if SCALE >= 0.5 else 16384
    run(m, reps, trials)

if __name__ == "__main__":
    main()
