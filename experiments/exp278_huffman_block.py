"""exp278: Huffman block redundancy vs p and block length; mismatch discount.
Deterministic. Grouped Huffman: distinct probs with multiplicities."""
import heapq, math, sys
from math import comb, log2

def huffman_cost_grouped(groups):
    # groups: list of (prob,count); returns average code length = sum of merged probs
    heap=[(p,c) for p,c in groups if c>0 and p>0]
    heapq.heapify(heap)
    total=sum(c for _,c in heap); cost=0.0
    if total<=1: return 0.0
    while total>1:
        p,c=heapq.heappop(heap)
        if c>=2:
            pairs=c//2
            if total==2 and c==2:
                cost+=2*p; total=1; break
            cost+=pairs*2*p
            heapq.heappush(heap,(2*p,pairs))
            total-=pairs
            if c%2: heapq.heappush(heap,(p,1))
        else:
            p2,c2=heapq.heappop(heap)
            cost+=p+p2
            heapq.heappush(heap,(p+p2,1))
            total-=1
            if c2>1: heapq.heappush(heap,(p2,c2-1))
    return cost

def block_groups(p,B):
    return [( (p**k)*((1-p)**(B-k)), comb(B,k)) for k in range(B+1)]

def H(p):
    return 0.0 if p in (0,1) else -p*log2(p)-(1-p)*log2(1-p)

def redundancy(p,B):
    return huffman_cost_grouped(block_groups(p,B))/B - H(p)

def huffman_lengths(probs):
    # returns code lengths via tree merges (small n)
    heap=[(pr,i,[i]) for i,pr in enumerate(probs)]; heapq.heapify(heap)
    depth=[0]*len(probs); uid=len(probs)
    if len(probs)==1: return [0]
    while len(heap)>1:
        p1,_,s1=heapq.heappop(heap); p2,_,s2=heapq.heappop(heap)
        for i in s1+s2: depth[i]+=1
        heapq.heappush(heap,(p1+p2,uid,s1+s2)); uid+=1
    return depth

if __name__=="__main__":
    smoke="--smoke" in sys.argv
    Bs=[1,2,3,5,8,10] if smoke else [1,2,3,5,8,10,12,16,20]
    for p in [0.01,0.05,0.1,0.2,0.3,0.5,0.9]:
        print("p",p,"H",round(H(p),4),{B:round(redundancy(p,B),5) for B in Bs},flush=True)
    # p scan at B=10
    scan=[(round(0.01*i,2),redundancy(0.01*i,10)) for i in range(1,51)]
    print("B10 scan max",max(scan,key=lambda x:x[1]),"p01",scan[0],"p25",scan[24],"p49",scan[48])
    # mismatch: 16-symbol Zipf true alpha=1, design alpha scan
    def zipf(alpha,m=16):
        w=[(i+1)**-alpha for i in range(m)]; s=sum(w); return [x/s for x in w]
    true=zipf(1.0); Ht=-sum(x*log2(x) for x in true)
    best=None
    for ai in range(0,61):
        alpha=ai*0.05; des=zipf(alpha); lens=huffman_lengths(des)
        L=sum(t*l for t,l in zip(true,lens))
        KL=sum(t*log2(t/d) for t,d in zip(true,des))
        disc=Ht+KL-L
        if best is None or disc>best[0]: best=(disc,alpha,L,Ht,KL)
        if ai%10==0: print("zipf design alpha",alpha,"L",round(L,4),"H+KL",round(Ht+KL,4),"discount",round(disc,4))
    print("zipf16 max discount",best)
    # block mismatch true p=.1 B=10 design q=.2 (patterns grouped by k, lengths per pattern)
    B=10
    true_probs=[]; des_probs=[]
    for k in range(B+1):
        for _ in range(comb(B,k)):
            true_probs.append(0.1**k*0.9**(B-k)); des_probs.append(0.2**k*0.8**(B-k))
    lens=huffman_lengths(des_probs)
    L=sum(t*l for t,l in zip(true_probs,lens))/B
    KL=sum(t*log2(t/d) for t,d in zip(true_probs,des_probs))/B
    print("block mismatch L/sym",L,"H+KL/sym",H(0.1)+KL,"discount",H(0.1)+KL-L)
