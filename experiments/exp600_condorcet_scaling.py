"""exp600: jury ceiling vs rho, saturation, competence sign, expert dilution."""
import math
from math import comb, exp, lgamma, sqrt
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp599_condorcet_correlated import binom_majority, bb_majority, beta_ceiling

def conv_majority(ps):
    dist = [1.0]
    for p in ps:
        nd = [0.0]*(len(dist)+1)
        for k, v in enumerate(dist):
            nd[k] += v*(1-p); nd[k+1] += v*p
        dist = nd
    return sum(dist[len(ps)//2+1:])

def main():
    mu = 0.6
    for rho in (0.01, 0.05, 0.1, 0.2, 0.5):
        print(f"rho={rho} ceiling={beta_ceiling(mu, rho):.6f} "
              f"n11={bb_majority(11, mu, rho):.6f} n101={bb_majority(101, mu, rho):.6f} "
              f"gain11to101={bb_majority(101, mu, rho)-bb_majority(11, mu, rho):.6f}")
    print(f"indep gain11to101={binom_majority(101, mu)-binom_majority(11, mu):.6f}")
    # n to close 90% of gap n=1 -> ceiling, rho=0.1
    ceil = beta_ceiling(mu, 0.1); target = mu + 0.9*(ceil-mu)
    for n in (3, 5, 9, 15, 25, 41, 71, 121, 201):
        print(f"saturation rho0.1 n={n} acc={bb_majority(n, mu, 0.1):.6f} target90={target:.6f}")
    for p in (0.45, 0.55):
        for n in (11, 101, 501):
            print(f"indep p={p} n={n} acc={binom_majority(n, p):.6f}")
    print(f"expert0.9+100x0.6 acc={conv_majority([0.9]+[0.6]*100):.6f}")
    print(f"101x0.6 acc={binom_majority(101, 0.6):.6f}")
    print(f"expert0.9+10x0.6 acc={conv_majority([0.9]+[0.6]*10):.6f} vs 11x0.6={binom_majority(11,0.6):.6f}")

if __name__ == "__main__":
    main()
