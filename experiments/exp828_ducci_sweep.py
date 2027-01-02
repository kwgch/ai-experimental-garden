"""exp828: Ducci sweep n=3..16 exact + integer Ducci MC."""
import itertools, random, statistics
from collections import Counter

def ducci_bin(v):
    n=len(v); return tuple(v[i]^v[(i+1)%n] for i in range(n))

def ducci_abs(v):
    n=len(v); return tuple(abs(v[i]-v[(i+1)%n]) for i in range(n))

def analyze(n):
    vanish=0; cycles=Counter(); max_transient=0
    for bits in itertools.product([0,1],repeat=n):
        seen={}; v=bits; t=0
        while v not in seen:
            seen[v]=t; v=ducci_bin(v); t+=1
            if not any(v):
                vanish+=1; break
        else:
            cycles[t-seen[v]]+=1
            max_transient=max(max_transient,seen[v])
    return vanish,cycles,max_transient

def main():
    for n in range(3,17):
        vanish,cycles,mt=analyze(n)
        m=2**((n & -n).bit_length()-1)
        pred=2**(m-n)
        print(f"n={n} m={m} vanish={vanish}/{2**n}={vanish/2**n:.6f} pred={pred:.6f} match={abs(vanish/2**n-pred)<1e-12} max_transient={mt} cycles={dict(sorted(cycles.items()))}")
    rng=random.Random(20270102)
    for n in [5,8]:
        vanish=0; steps=[]; periods=[]; reps=20000
        for _ in range(reps):
            v=tuple(rng.randrange(10) for _ in range(n)); seen={}; t=0
            while v not in seen and t<500:
                seen[v]=t
                if not any(v):
                    vanish+=1; steps.append(t); break
                v=ducci_abs(v); t+=1
            else:
                periods.append(t-seen.get(v,t))
        print(f"int n={n} vanish={vanish}/{reps}={vanish/reps:.5f}", end="")
        if steps: print(f" steps mean={statistics.mean(steps):.3f} median={statistics.median(steps)} max={max(steps)}",end="")
        if periods:
            c=Counter(periods)
            print(f" period median={statistics.median(periods)} mode={c.most_common(3)} max={max(periods)}",end="")
        print()

if __name__=="__main__":
    main()
