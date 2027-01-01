"""Follow-up sweep for exp717 spaced repetition (transfer I x L)."""
from exp717_spaced_repetition import simulate, summarise

def main():
    summarise("sigma0_r1", *simulate(1.0, seed=801, sigma=0.0))
    summarise("sigma12_r1", *simulate(1.0, seed=802, sigma=1.2))
    summarise("sigma0_r2", *simulate(2.0, seed=803, sigma=0.0))
    summarise("sigma12_r2", *simulate(2.0, seed=804, sigma=1.2))
    summarise("a8_r16", *simulate(1.6, seed=805, a=8.0))
    summarise("a2_r2", *simulate(2.0, seed=806, a=2.0))
    summarise("K10_r13", *simulate(1.3, seed=807, K=10))
    summarise("K5_r25", *simulate(2.5, seed=808, K=5))
    summarise("S0med14_r1", *simulate(1.0, seed=809, S0med=14.0))
    summarise("S0med3_r2", *simulate(2.0, seed=810, S0med=3.0))
    summarise("fail10_r1", *simulate(1.0, seed=811, fail=1.0))
    summarise("fail07_r1_ref", *simulate(1.0, seed=812, fail=0.7))

if __name__ == "__main__":
    main()
