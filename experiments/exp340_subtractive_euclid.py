"""exp340: subtractive Euclid (= quotient sum - 1) vs binary GCD vs modulo."""
import sys, random, statistics as st

def quotients(a, b):
    qs = []
    while b:
        qs.append(a // b)
        a, b = b, a % b
    return qs

def subtractive_bruteforce(a, b):
    c = 0
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
        c += 1
    return c

def binary_gcd_steps(a, b):
    """Count loop iterations of binary GCD (halvings + subtractions)."""
    c = 0
    while a != b:
        c += 1
        if a % 2 == 0 and b % 2 == 0:
            a //= 2; b //= 2
        elif a % 2 == 0:
            a //= 2
        elif b % 2 == 0:
            b //= 2
        elif a > b:
            a = (a - b) // 2
        else:
            b = (b - a) // 2
    return c

def run(N, reps, seed):
    rng = random.Random(seed)
    sub, mod, bin_ = [], [], []
    for _ in range(reps):
        a = rng.randint(1, N); b = rng.randint(1, N - 1)
        if b >= a:
            b += 1
        if a < b:
            a, b = b, a
        qs = quotients(a, b)
        sub.append(sum(qs) - 1)
        mod.append(len(qs))
        bin_.append(binary_gcd_steps(a, b))
    return sub, mod, bin_

def q(sv, frac):
    return sv[min(len(sv) - 1, int(frac * len(sv)))]

def report(tag, sub, mod, bin_):
    ss = sorted(sub)
    trim = ss[:int(0.99 * len(ss))]
    print(f"{tag} reps={len(sub)}")
    print(f"sub mean={st.fmean(sub):.4f} median={st.median(sub)} sd={st.pstdev(sub):.2f} q90={q(ss,0.90)} q99={q(ss,0.99)} max={ss[-1]} mean/median={st.fmean(sub)/st.median(sub):.4f}")
    print(f"sub trim99_mean={st.fmean(trim):.4f} mean-trim={st.fmean(sub)-st.fmean(trim):.4f} top1pct_share={sum(ss[int(0.99*len(ss)):])/sum(ss):.4f}")
    print(f"mod mean={st.fmean(mod):.4f} median={st.median(mod)} max={max(mod)}")
    print(f"bin mean={st.fmean(bin_):.4f} median={st.median(bin_)} sd={st.pstdev(bin_):.3f} q99={q(sorted(bin_),0.99)} max={max(bin_)} bin/mod_mean_ratio={st.fmean(bin_)/st.fmean(mod):.4f}")

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    reps = max(2000, int(200000 * scale))
    report("N=1e6", *run(1_000_000, reps, 1340))
    report("N=1e3", *run(1000, reps, 2340))
    report("N=1e6_seed2", *run(1_000_000, reps // 2, 3340))

if __name__ == "__main__":
    main()
