"""exp827: binary Ducci map, transfer E (rescue cliff at power-of-two length)."""
import itertools, statistics

def ducci_bin(v):
    n=len(v); return tuple(v[i]^v[(i+1)%n] for i in range(n))

def ducci_abs(v):
    n=len(v); return tuple(abs(v[i]-v[(i+1)%n]) for i in range(n))

def analyze(n):
    vanish=0; steps=[]; cycles={}; max_transient=0; fixed_nonzero=0
    for bits in itertools.product([0,1],repeat=n):
        seen={}; v=bits; t=0
        while v not in seen:
            seen[v]=t; v=ducci_bin(v); t+=1
            if not any(v):
                vanish+=1; steps.append(t); break
        else:
            cyc_len=t-seen[v]; cycles[cyc_len]=cycles.get(cyc_len,0)+1
            max_transient=max(max_transient,seen[v])
            if cyc_len==1 and any(bits): fixed_nonzero+=1
    return vanish,2**n,steps,cycles,max_transient,fixed_nonzero

def main():
    for n in [6,7,8,9,10]:
        vanish,total,steps,cycles,mt,fnz=analyze(n)
        print(f"n={n} vanish={vanish}/{total}={vanish/total:.6f} cycles={dict(sorted(cycles.items()))} max_transient={mt} fixed_nonzero={fnz}")
        if steps:
            print(f"  steps mean={statistics.mean(steps):.4f} median={statistics.median(steps)} max={max(steps)} P(<=6)={sum(s<=6 for s in steps)/len(steps):.4f}")
    steps=[]; nonvanish=0
    for v0 in itertools.product(range(4),repeat=8):
        v=v0; t=0
        while any(v) and t<200:
            v=ducci_abs(v); t+=1
        if any(v): nonvanish+=1
        else: steps.append(t)
    print(f"Z4 n=8 nonvanish={nonvanish}/65536 steps mean={statistics.mean(steps):.4f} median={statistics.median(steps)} max={max(steps)}")

if __name__=="__main__":
    main()
