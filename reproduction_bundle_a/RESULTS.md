# Independent reproduction bundle A

These scripts were implemented from the issue specification only. No existing repository experiment implementations, journals, results, or predictions were read or used; only top-level repository file names were inspected.

Run each script with `python reproduction_bundle_a/NNN.py` from the repository root. Experiment 051 requires NumPy and SciPy; the others use only the Python standard library. The results below are the scripts' output, in issue order. Values are rounded for display.

## Experiment 036: branching-process extinction

Python standard library; Decimal precision 50. PGF iteration begins at zero and stops when the absolute change is below 1e-15; reported q is the new iterate. Moments use exact decimal arithmetic.

| Distribution | Mean | Variance | P(0) | q |
|---|---:|---:|---:|---:|
| m=1.2 A | 1.2 | 0.96 | 0.4 | 0.666666666667 |
| m=1.2 B | 1.2 | 0.96 | 0.2 | 0.618033988750 |
| m=1.2 C | 1.2 | 0.96 | 0.1 | 0.543689012692 |
| m=1.05 A | 1.050 | 0.997500 | 0.475 | 0.904761904762 |
| m=1.05 B | 1.050 | 0.997500 | 0.3 | 0.901529776453 |
| m=1.05 C | 1.0500 | 0.99750000 | 0.2125 | 0.898003190001 |

Simulation: Python `random.Random` (MT19937), one uniform per individual in generation order; cumulative-probability inverse CDF (a boundary goes to the next interval). Stop immediately when the next generation exceeds 500, at extinction, or after 200 generations. Each distribution has 20,000 trials; fresh seed shown below. The SE is sqrt(p(1-p)/n), also the SE of the difference from deterministic q.

| Distribution | Seed | Extinction | SE | simulated − q |
|---|---:|---:|---:|---:|
| m=1.2 A | 3601 | 0.665100 | 0.003337 | -0.001567 |
| m=1.2 B | 3602 | 0.618700 | 0.003434 | +0.000666 |
| m=1.2 C | 3603 | 0.544000 | 0.003522 | +0.000311 |

## Experiment 062: coupon collector

Python standard library, `random.Random` (MT19937); independent seeds per run. Mean SE = sample SD (ddof=1)/sqrt(n); binary SE = sqrt(p(1-p)/n). Median and SD SEs use 100 consecutive equal-size batches: SD of the batch estimates divided by sqrt(100); medians average the middle pair. All reported ± values are SEs.

Exact theory: E[T] = 100 H_100 = 518.737751763962; SD[T] = sqrt(sum_(k=1)^100 (1-k/100)/(k/100)^2) = 125.821704209111. The independent geometric waits have success probabilities k/100.

Equal-probability runs: per trial draw 99 uniforms, in stage order j=2..100; stage 1 is deterministically 1. Inverse geometric transform uses 1+floor(log(1-U)/log(1-p)).

| Seed | n | mean T ± SE | median T ± SE | sample SD ± SE | P(T≤461) ± SE | max wait mean ± SE | last wait mean ± SE | last/T mean ± SE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6201 | 40000 | 517.734175 ± 0.626633 | 495.000 ± 0.751056 | 125.326666 ± 0.667734 | 0.370750 ± 0.002415 | 124.577975 ± 0.448779 | 99.661425 ± 0.495607 | 0.171916 ± 0.000655 |
| 6202 | 40000 | 519.094900 ± 0.629640 | 497.000 ± 0.702208 | 125.928095 ± 0.690873 | 0.367175 ± 0.002410 | 125.026075 ± 0.450186 | 100.002850 ± 0.496908 | 0.172085 ± 0.000655 |

Direct cross-check: seed 6203, 3,000 trials; draw uniform integers using `randrange(100)` until all appear; mean T ± SE = 521.964333 ± 2.343060.

Rare coupon: independent unit-rate Poisson embedding, 100 exponential first-arrival uniforms in type order (rare first); then exponential inter-arrival uniforms for the conditional Poisson number of extra arrivals before the last first arrival, stopping with the first arrival beyond that interval. Total draws = 100 + extras. Independent Poisson streams have rates 0.005 and 0.995/99; their superposition has iid coupon labels with these probabilities, so its arrival order and completion index equal direct sampling. Continuous-time ties have probability zero; exact floating-point ties select the first index.

| Seed | n | P(rare last) ± SE | mean T ± SE |
|---:|---:|---:|---:|
| 6204 | 40000 | 0.088950 ± 0.001423 | 534.967200 ± 0.724507 |
| 6205 | 40000 | 0.090875 ± 0.001437 | 532.592250 ± 0.713246 |

## Experiment 040: broken stick

Python standard library; independent `random.Random` (MT19937) seed per condition. In trial order, cuts and normalized generators draw m−1 or m uniforms respectively; exponentials use −log(1−U). Sequential draws `randrange(current piece count)` then one uniform per split; replace the chosen piece in place and append the other. A zero normalization sum is replaced by equal pieces; ties are retained. The median averages the middle pair. SD uses ddof=1. Mean SE is sample SD/sqrt(n); probability SE is sqrt(p(1−p)/n); median and SD SEs are the SD of 100 equal consecutive batch estimates divided by sqrt(100).

Exact cuts theory: uniform spacings on the simplex. Inclusion–exclusion gives F(max≤x) = Σ_k (−1)^k C(m,k) max(1−kx,0)^(m−1); integrating its tail gives E[max]=H_m/m, while the shifted simplex gives E[min]=1/m².

E[max] = 7381/25200 = 0.292896825397; E[min] = 1/100 = 0.010000000000; P(max>0.5) = 0.019531250000; F(0.27) = 0.452743967714; F(0.28) = 0.507820258298.

| m | Generator | n | Seed | mean max ± SE | SD max ± SE | median max ± SE | P(max>0.5) ± SE | mean min ± SE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | cuts | 200000 | 4001 | 0.2928905 ± 0.0001775 | 0.0793589 ± 0.0001568 | 0.2782642 ± 0.0001998 | 0.0195600 ± 0.0003097 | 0.0100183 ± 0.0000202 |
| 10 | uniform | 200000 | 4002 | 0.1866619 ± 0.0000713 | 0.0318832 ± 0.0000764 | 0.1817071 ± 0.0000772 | 0.0000050 ± 0.0000050 | 0.0172990 ± 0.0000312 |
| 10 | exponential | 200000 | 4003 | 0.2927811 ± 0.0001769 | 0.0791243 ± 0.0001565 | 0.2784190 ± 0.0002161 | 0.0193450 ± 0.0003080 | 0.0099875 ± 0.0000202 |
| 10 | sequential | 200000 | 4004 | 0.4875773 ± 0.0004061 | 0.1815969 ± 0.0002455 | 0.4521480 ± 0.0005210 | 0.4029600 ± 0.0010968 | 0.0027885 ± 0.0000101 |
| 3 | cuts | 100000 | 4005 | 0.6112221 ± 0.0004477 | 0.1415869 ± 0.0002672 | 0.5920051 ± 0.0006758 | 0.7507700 ± 0.0013679 | 0.1110590 ± 0.0002486 |
| 3 | uniform | 100000 | 4006 | 0.5235938 ± 0.0003734 | 0.1180799 ± 0.0002813 | 0.5001922 ± 0.0004240 | 0.5008200 ± 0.0015811 | 0.1527753 ± 0.0002756 |
| 3 | sequential | 100000 | 4007 | 0.6628969 ± 0.0005279 | 0.1669362 ± 0.0002821 | 0.6443805 ± 0.0008385 | 0.8074100 ± 0.0012470 | 0.0945646 ± 0.0002460 |
| 30 | cuts | 100000 | 4008 | 0.1330451 ± 0.0001073 | 0.0339399 ± 0.0000940 | 0.1268245 ± 0.0001286 | 0.0000000 ± 0.0000000 | 0.0011122 ± 0.0000034 |
| 30 | uniform | 100000 | 4009 | 0.0651628 ± 0.0000213 | 0.0067327 ± 0.0000203 | 0.0645119 ± 0.0000261 | 0.0000000 ± 0.0000000 | 0.0021066 ± 0.0000062 |
| 30 | sequential | 100000 | 4010 | 0.3790947 ± 0.0005410 | 0.1710659 ± 0.0004461 | 0.3393978 ± 0.0006690 | 0.2092300 ± 0.0012863 | 0.0000544 ± 0.0000004 |

## Experiment 051: site and bond percolation

NumPy 2.2.6, SciPy 1.15.3; NumPy `Generator(PCG64)` with a fresh seed per condition. Per trial site draws L×L uniforms in row-major order; bond draws all L×(L−1) horizontal uniforms row-major, then (L−1)×L vertical uniforms row-major. Threshold is U<p. `scipy.ndimage.label` uses 4-neighbour connectivity. For bonds, an expanded lattice labels open edges and nodes, but cluster sizes count only node pixels. Empty site grids give largest fraction 0. Spanning SE = sqrt(p̂(1−p̂)/n); mean-fraction SE = sample SD (ddof=1)/sqrt(n).

| Kind | L | p | n | Seed | spanning ± SE | largest fraction ± SE |
|---|---:|---:|---:|---:|---:|---:|
| site | 64 | 0.5 | 2000 | 5101 | 0.001000 ± 0.000707 | 0.040603 ± 0.000345 |
| site | 64 | 0.5927 | 2000 | 5102 | 0.496500 ± 0.011180 | 0.285113 ± 0.002345 |
| site | 64 | 0.7 | 2000 | 5103 | 1.000000 ± 0.000000 | 0.680369 ± 0.000290 |
| site | 32 | 0.55 | 1500 | 5104 | 0.138667 ± 0.008923 | 0.178607 ± 0.002117 |
| site | 128 | 0.55 | 1500 | 5105 | 0.002000 ± 0.001154 | 0.054333 ± 0.000581 |
| site | 64 | 0.5927 | 1000 | 5106 | 0.533000 ± 0.015777 | 0.290861 ± 0.003296 |
| bond | 64 | 0.5 | 2000 | 5107 | 0.505500 ± 0.011180 | 0.408842 ± 0.003309 |
| bond | 64 | 0.5 | 1000 | 5108 | 0.541000 ± 0.015758 | 0.416127 ± 0.004720 |

## Experiment 058: continued-fraction partial quotients

Python standard library; `random.Random` (MT19937), one uniform per trial, with zero redrawn for uniform inputs. Each seed starts a fresh stream. Gauss-map arithmetic uses binary64; exact zero before the requested length pads with the last quotient. Robustness uses x=2**U−1, substituting 0.5 when x≤0. No extra draws are made for padding.

Binary SE = sqrt(p̂(1−p̂)/n); mean SE = sample SD (ddof=1)/sqrt(n). Median SE is the SD of 100 consecutive batch medians divided by 10 (middle-pair median). Maximum SE is the exact empirical n-out-of-n bootstrap SD; it is unstable for an unbounded heavy tail. The geometric-mean SE uses the delta method on per-trial mean log(a6..a30), preserving within-orbit correlations. The reported difference uses independent-run SEs in quadrature. Heavy-tail sample mean SEs can be unstable.

Gauss–Kuzmin theory: P(a=k)=log₂(1+1/(k(k+2))), so P(a=1)=log₂(4/3)=0.415037499279, P(a≥10)=log₂(11/10)=0.137503523750.

Main run: seed 5801, n=200000, padded orbits=0.

| Event | Probability ± SE |
|---|---:|
| a1=1 | 0.5005800 ± 0.0011180 |
| a2=1 | 0.3874400 ± 0.0010893 |
| a5=1 | 0.4170700 ± 0.0011025 |
| a20=1 | 0.4134400 ± 0.0011012 |
| a20≥10 | 0.1378650 ± 0.0007709 |

a20 median = 2 ± 0.0000000; mean = 33.7101900 ± 16.4531597; maximum = 3276315 ± 1509232.6227314.

Pooled geometric mean a6..a30 = 2.6870850 ± 0.0013320.

Growth batch: seed 5802, n=10000, padded orbits=0, mean a20 = 12.5788000 ± 2.0670526.

Growth batch: seed 5803, n=160000, padded orbits=0, mean a20 = 20.6654562 ± 3.0468324.

Robustness: seed 5804, n=200000, padded orbits=0, P(a1=1) = 0.4127000 ± 0.0011009; main minus robustness = +0.0878800 ± 0.0015690.
