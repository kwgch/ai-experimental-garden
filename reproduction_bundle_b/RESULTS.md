# Independent reproduction bundle B

These reproductions were implemented from the issue specification without reading any existing implementation, journal, results, or predictions in this repository. No such content was encountered or used. During development, the prime script briefly checked two prime counts against values recalled from model knowledge; those checks were removed, and the reported values come from the sieve.

## Experiment 064: Ehrenfest urn mixing

Python standard library; the full finite-state distribution is iterated in binary64, starting at zero. Stationary binomial probabilities use integer binomial coefficients; sums use `math.fsum`. The printed precision was checked against a 50-digit Decimal calculation. TV is half the sum of absolute differences. The non-lazy chain alternates parity; its variance ratio alone does not measure convergence.

| n | kernel | t | TV | mean | variance | variance/(n/4) |
|---:|---|---:|---:|---:|---:|---:|
| 100 | lazy | 58 | 0.99882281 | 22.08669307 | 12.65698834 | 0.50627953 |
| 100 | lazy | 115 | 0.90352522 | 34.25954134 | 19.66100952 | 0.78644038 |
| 100 | lazy | 172 | 0.63613838 | 41.12387366 | 22.85521529 | 0.91420861 |
| 100 | lazy | 230 | 0.38323866 | 45.04475922 | 24.19061283 | 0.96762451 |
| 100 | lazy | 345 | 0.12423294 | 48.44004475 | 24.89233400 | 0.99569336 |
| 100 | lazy | 460 | 0.03921475 | 49.50891178 | 24.98664091 | 0.99946564 |
| 100 | non-lazy | 115 | 0.59488246 | 45.10256468 | 23.64942390 | 0.94597696 |
| 100 | non-lazy | 230 | 0.50000000 | 49.52030255 | 24.97688485 | 0.99907539 |
| 100 | non-lazy | 460 | 0.50000000 | 49.99539781 | 24.99999613 | 0.99999985 |
| 400 | lazy | 599 | 0.97862361 | 155.34606801 | 87.54545566 | 0.87545456 |
| 400 | lazy | 1198 | 0.38252825 | 190.03013179 | 99.00819240 | 0.99008192 |
| 400 | lazy | 2396 | 0.01983118 | 199.50300864 | 99.99570215 | 0.99995702 |

## Experiment 066: Secretary thresholds

Python standard-library `random.Random` (MT19937): seed 66001000 for n=1000, seed 66000100 for n=100. Each trial consumes exactly n `random()` uniforms in candidate order; all thresholds reuse the same sequence and strategy evaluation draws no randomness. The rule uses strict records, resolves ties for the maximum by earliest occurrence, and accepts the last candidate when no subsequent record appears. For r=0 it accepts the first. Threshold counts use floor(xn), with binary64 x including 1/e. SEs are sample SD/sqrt(trials), ddof=1, for both Bernoulli success and accepted values. Displayed numbers use Python formatting to 12 decimal places.

The exact combinatorial probability is 1/n for r=0, and `(r/n) * sum(1/k for k in r..n-1)` for 1 ≤ r < n. Computation uses rational arithmetic.

| n | trials | x | r | MC P(best) | SE | mean value | SE | exact P(best) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 15000 | 0 | 0 | 0.000800000000 | 0.000230855408 | 0.499097395200 | 0.002361928005 | 0.001000000000 |
| 1000 | 15000 | 0.05 | 50 | 0.146200000000 | 0.002884832546 | 0.965582675538 | 0.001020515926 | 0.150263276111 |
| 1000 | 15000 | 0.1 | 100 | 0.226466666667 | 0.003417515618 | 0.945064985514 | 0.001430265645 | 0.230709334291 |
| 1000 | 15000 | 0.15 | 150 | 0.283000000000 | 0.003678083997 | 0.919543773984 | 0.001743435255 | 0.284993540786 |
| 1000 | 15000 | 0.2 | 200 | 0.320800000000 | 0.003811402951 | 0.894650363986 | 0.001970429950 | 0.322287982486 |
| 1000 | 15000 | 0.25 | 250 | 0.347666666667 | 0.003888527367 | 0.870044667538 | 0.002146854478 | 0.346948902779 |
| 1000 | 15000 | 0.3 | 300 | 0.361800000000 | 0.003923571115 | 0.844102244208 | 0.002298915259 | 0.361542094075 |
| 1000 | 15000 | 1/e | 367 | 0.364600000000 | 0.003930074516 | 0.811306048658 | 0.002446133534 | 0.368195085633 |
| 1000 | 15000 | 0.4 | 400 | 0.362200000000 | 0.003924508986 | 0.794909433742 | 0.002508974416 | 0.366816467750 |
| 1000 | 15000 | 0.5 | 500 | 0.345066666667 | 0.003881672574 | 0.745590780946 | 0.002644126030 | 0.346823715280 |
| 1000 | 15000 | 0.6 | 600 | 0.302266666667 | 0.003749805239 | 0.697246469673 | 0.002711326273 | 0.306695463148 |
| 1000 | 15000 | 0.7 | 700 | 0.249533333333 | 0.003533449062 | 0.647614363650 | 0.002721898393 | 0.249822521471 |
| 100 | 60000 | 0 | 0 | 0.010716666667 | 0.000420356920 | 0.500623333260 | 0.001180021617 | 0.010000000000 |
| 100 | 60000 | 0.05 | 5 | 0.152400000000 | 0.001467289979 | 0.891144354998 | 0.000593585438 | 0.154702209215 |
| 100 | 60000 | 0.1 | 10 | 0.230666666667 | 0.001719798987 | 0.904466677058 | 0.000702937872 | 0.234840926367 |
| 100 | 60000 | 0.15 | 15 | 0.286583333333 | 0.001845971894 | 0.893641432414 | 0.000835278522 | 0.288872278662 |
| 100 | 60000 | 0.2 | 20 | 0.325050000000 | 0.001912224508 | 0.876728796280 | 0.000941280872 | 0.325927572099 |
| 100 | 60000 | 0.25 | 25 | 0.349150000000 | 0.001946141760 | 0.857134832317 | 0.001029549745 | 0.350354834972 |
| 100 | 60000 | 0.3 | 30 | 0.362350000000 | 0.001962380903 | 0.835370127144 | 0.001104921600 | 0.364717116016 |
| 100 | 60000 | 1/e | 36 | 0.369216666667 | 0.001970192890 | 0.807791615530 | 0.001180049852 | 0.371014595504 |
| 100 | 60000 | 0.4 | 40 | 0.368200000000 | 0.001969063387 | 0.789007227877 | 0.001221553846 | 0.369533791481 |
| 100 | 60000 | 0.5 | 50 | 0.349150000000 | 0.001946141760 | 0.740687516112 | 0.001296532310 | 0.349086089655 |
| 100 | 60000 | 0.6 | 60 | 0.307866666667 | 0.001884535016 | 0.691636640741 | 0.001336369554 | 0.308504262813 |
| 100 | 60000 | 0.7 | 70 | 0.251200000000 | 0.001770601099 | 0.642748443205 | 0.001342864329 | 0.251178532001 |

For n=1000, the exact maximum over r=1..999 is **0.368195617202** at r=368. This maximum minus the smaller of the exact probabilities at r=200 and r=500 is **0.045907634716**.

## Experiment 069: Prime races, gaps, and twins

Python standard library; an odd-number sieve counts every prime up to N=50,000,000 inclusively. For D4, 2 belongs to neither class; for D3, 2 contributes +1 and 3 contributes zero. The sign occupancy counts each integer x in [1000,N] once, updating D4 at a prime before counting that x. Gaps are between consecutive primes with the upper endpoint within the specified bound; ties choose the earliest occurrence.

| quantity | value |
|---|---:|
| π(N) | 3001134 |
| π(N)/(N/ln N) | 1.064054074265 |
| D4 | 229 |
| sqrt(N)/ln N | 398.874879383521 |
| sqrt(π(N)) | 1732.378134242060 |
| D3 | 173 |
| occupancy window length | 49999001 |
| positive fraction | 0.999310386222 |
| negative fraction | 0.000612492238 |
| zero fraction | 0.000077121541 |
| first prime with D4 < 0 | 26861 |
| maximum gap, q ≤ N | 220 |
| corresponding p, q | 47326693, 47326913 |
| maximum gap/(ln N)² | 0.700045145374 |
| maximum gap, q ≤ 10,000,000 | 154 |
| corresponding p, q | 4652353, 4652507 |
| maximum gap/(ln 10,000,000)² | 0.592779619179 |
| twin-prime pairs p, p+2 ≤ N | 239101 |
| Hardy–Littlewood point prediction | 210065.033793178387 |
| count/prediction | 1.138223699978 |

The point prediction is `2 C2 N/(ln N)²`, with twin-prime constant C2 = 0.6601618158468695735.

## Experiment 071: Inspection paradox

Python standard library `random.Random` (MT19937); primary seeds 71001–71005 and independent repeat seeds 71101–71105 in the order shown. Per wait, first sample the length-biased headway, then one `random()` for U. Deterministic uses no headway draws; exponential uses `gammavariate(2, 10)`; lognormal uses `lognormvariate(log(10)+sigma²/2, sigma)`; twopoint uses one `random() < 0.95` for headway 19, otherwise 1. Gamma and normal generators may consume a variable number of uniforms through rejection. `random()` is uniform on [0,1); W = U H_lb.

Primary n=1,000,000; independent repeat n=200,000. SD uses ddof=1. Median is the average of the two central order statistics. Mean SE is sample SD/sqrt(n); probability SE is sqrt(p(1-p)/n). SD SE uses the fourth-central-moment delta-method estimate sqrt((m4 - (n-3)/(n-1)*s^4)/n)/(2s). Median SE is half the distance between linearly interpolated empirical quantiles at 0.5 ± 0.5/sqrt(n), a local asymptotic spacing estimate. All SEs are estimates; strict W > 10 is used.

Theoretical E[W] = E[H²]/(2 E[H]): 5 for deterministic, 10 for exponential, 5 exp(sigma²) for lognormal, and (1²+19²)/40 for twopoint.

| kind | seed | mean (SE) | SD (SE) | median (SE) | P(W>10) (SE) | exact mean | repeat seed | repeat mean (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deterministic | 71001 | 5.001844 (0.002887) | 2.886929 (0.001290) | 5.005932 (0.005011) | 0.000000 (0.000000) | 5.000000000 | 71101 | 4.994417 (0.006447) |
| exponential | 71002 | 9.997446 (0.009997) | 9.997009 (0.014146) | 6.937092 (0.010048) | 0.367217 (0.000482) | 10.000000000 | 71102 | 10.001780 (0.022415) |
| lognormal_1.0 | 71003 | 13.583829 (0.021967) | 21.967000 (0.149949) | 6.867634 (0.011073) | 0.382838 (0.000486) | 13.591409142 | 71103 | 13.586313 (0.049199) |
| lognormal_1.5 | 71004 | 47.438166 (0.159470) | 159.470404 (3.805154) | 12.257283 (0.028133) | 0.546423 (0.000498) | 47.438679182 | 71104 | 47.795784 (0.364401) |
| twopoint | 71005 | 9.046706 (0.005695) | 5.695041 (0.002481) | 8.990302 (0.010730) | 0.449699 (0.000497) | 9.050000000 | 71105 | 9.052609 (0.012745) |

## Experiment 042: Pólya's urn

NumPy `Generator(PCG64)`: 20,000 trials per condition, 1,000 direct draws per trial. Each condition has its own listed simulation seed; for each draw the generator emits one uniform for every trial in ascending index order, before proceeding to the next draw. A red draw occurs if the uniform is less than the current red fraction, followed by replacement and reinforcement.

The median and percentiles use NumPy's linear interpolation convention, at index `(n-1)*p` of sorted fractions. SD uses ddof=1. SEs of mean, SD and quantiles are the sample SD (ddof=1) of 1,000 nonparametric bootstrap estimates, resampling whole trials with replacement using the separate listed PCG64 seed. Indices are generated in batches of 32, with resample rows and trial-index slots in row-major order. Probability SEs are sqrt(p̂(1-p̂)/20,000). Central interval endpoints are included; tail endpoints are excluded. Parentheses contain SEs; zero plug-in SE does not establish zero uncertainty.

| condition | simulation seed | bootstrap seed | mean (SE) | SD (SE) | median (SE) | 10th percentile (SE) | 90th percentile (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| a=b=c=1 | 420421 | 421421 | 0.502013 (0.002018) | 0.287345 (0.000915) | 0.503000 (0.003330) | 0.103000 (0.002575) | 0.900000 (0.002215) |
| a=b=5, c=1 | 420422 | 421422 | 0.499870 (0.001090) | 0.150768 (0.000651) | 0.500000 (0.001514) | 0.300000 (0.001665) | 0.699000 (0.002170) |
| a=b=1, c=5 | 420423 | 421423 | 0.498224 (0.002906) | 0.424066 (0.000752) | 0.497500 (0.011676) | 0.000000 (0.000000) | 1.000000 (0.000000) |
| a=b=1, c=0 | 420424 | 421424 | 0.500011 (0.000113) | 0.015729 (0.000080) | 0.500000 (0.000071) | 0.480000 (0.000299) | 0.520000 (0.000147) |
| a=b=c=1 repeat | 420425 | 421425 | 0.502968 (0.002136) | 0.288318 (0.000938) | 0.503000 (0.003915) | 0.102000 (0.002352) | 0.901000 (0.002066) |

| condition | P(0.4 ≤ fraction ≤ 0.6) (SE) | P(fraction > 0.9 or < 0.1) (SE) | P(first 5 red) (SE) | P(last 5 red) (SE) |
|---|---:|---:|---:|---:|
| a=b=c=1 | 0.205100 (0.002855) | 0.196950 (0.002812) | 0.164450 (0.002621) | 0.166050 (0.002631) |
| a=b=5, c=1 | 0.468450 (0.003528) | 0.001500 (0.000274) | 0.060800 (0.001690) | 0.064300 (0.001734) |
| a=b=1, c=5 | 0.064900 (0.001742) | 0.678050 (0.003304) | 0.355000 (0.003384) | 0.352850 (0.003379) |
| a=b=1, c=0 | 1.000000 (0.000000) | 0.000000 (0.000000) | 0.031650 (0.001238) | 0.030400 (0.001214) |
| a=b=c=1 repeat | 0.202100 (0.002840) | 0.198200 (0.002819) | 0.169450 (0.002653) | 0.168550 (0.002647) |

Exact main-condition P(first 5 red) = (1/2)(2/3)(3/4)(4/5)(5/6) = 1/6 = 0.166666666667.
