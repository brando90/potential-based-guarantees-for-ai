# Anarres pre-RL signal density and sampler replay

**Overall NOT_ESTABLISHED · replay BLOCKED** (numerically checked). The public release provides 1,024 of the required 4,000 training candidates per scale. The [missing 2,976 per scale](BLOCKED.md) prevent a comparison with uniform sampling from the original pool.

| Check | Decision | Evidence (numerically checked) |
|---|---|---|
| Upstream regression | **SUPPORTED** | The regenerated mechanism CSV matches the published file byte for byte. |
| Admitted advantage identity and reproduction of ρ | **SUPPORTED** | The mean baseline exactly recovers the mechanism table. Leave-one-out recovers the sensitivity table within floating-point tolerance. |
| Unscaled leave-one-out density as a match for the mechanism table | **NOT_SUPPORTED** | The maximum absolute discrepancy is 4.402181517000685 units of mass per million generated tokens. |
| Top-k or IGW versus uniform | **NOT_ESTABLISHED** | No eligible draws at 1.7B, 4B, 8B or 14B. No scale has an observed pass or failure. |

## Which baseline does the release use? (cited and numerically checked)

The [study description](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/README.md) describes leave-one-out (LOO) advantages. All 32 [training configs](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/configs) enable LOO and overlong filtering and disable reward normalization. The [summary script](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/scripts/summarize_prerl.py) subtracts the **full group mean** and admits only responses with `truncated=false`. All generated tokens enter the denominator. The [mechanism table](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/results/mechanism/prerl_rho_h.csv) follows this script. The [sensitivity table](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/results/sensitivity/prerl_coordinate_table.csv) matches LOO.

[Regression log](logs/regression.txt) · [Identity and cell log](logs/identity.txt) · [Tests](logs/tests.txt) · [Frozen protocol](PROTOCOL.md)

The [regression harness](scripts/regression.py) ran the unmodified `summarize_prerl.py` first, then `reproduce_tables.py`. The latter prints endpoints from saved curves and summaries. It covered all 16 primary endpoint cells and 8 robustness policies. All 130 manifest entries passed SHA-256 verification. The comparison used the original Git blob even though the summarizer writes to the table path.

## Binary advantage identities (analytical)

Let $r_i$ be a binary reward and $d_i$ the indicator that the response was admitted. Compute the baseline on **all** $G$ responses before applying $d_i$. Write $K=\sum_i r_i$, $a=\sum_i d_i r_i$, $b=\sum_i d_i(1-r_i)$, and $N=a(G-K)+bK$. For either baseline the mass is $M=\sum_i d_i|A_i|$.

$$
A_i^{\rm mean}=r_i-K/G,\qquad
A_i^{\rm LOO}=r_i-\frac{K-r_i}{G-1}=\frac{G}{G-1}A_i^{\rm mean}.
$$

A success contributes $(G-K)/G$ and a failure contributes $K/G$ in absolute value under the mean baseline. Thus

$$
M_{\rm mean}=\frac{N}{G},\qquad M_{\rm LOO}=\frac{N}{G-1}.
$$

For standardized advantages, divide either mass by the same full-group reward standard deviation. With $D=\sqrt{K(G-K)}$, the population SD is $D/G$ and the sample SD is $D/\sqrt{G(G-1)}$. The mean-baseline masses become $N/D$ and $(N/D)\sqrt{(G-1)/G}$ respectively. Multiply each by $G/(G-1)$ for LOO. Define zero mass for constant rewards, with no stabilizing epsilon. These are diagnostic variants.

**The distinction between a realized group and an expectation matters.** With all responses admitted, $N=2K(G-K)$. Given the empirical rate $\hat p=K/G$, the realized mean-baseline mass is $2G\hat p(1-\hat p)$. For independent Bernoulli rewards with true rate $p$, $K(G-K)$ counts ordered success–failure pairs, so its expectation is $G(G-1)p(1-p)$. Hence

$$
\mathbb E M_{\rm LOO}=2Gp(1-p),\qquad
\mathbb E M_{\rm mean}=2(G-1)p(1-p)
\quad\text{(all admitted)}.
$$

Only unstandardized LOO gives the first expectation in general. With admission, the count formulas still hold without independence. If reward–admission pairs are independent and identically distributed across responses and $q_r=\Pr(d_i=1\mid r_i=r)$ for both reward classes, the ordered-pair argument gives $\mathbb E M_{\rm LOO}=Gp(1-p)(q_1+q_0)$. The mean version replaces $G$ by $G-1$. Consequently success variance alone generally cannot determine admitted mass or its density per token.

## Error audit (numerically checked)

All tables below use the full public OpenR1-Math **train** probes under Qwen3 Base starting policies, with stored `math_correct` rewards and configured `hf_math_verify`. The [independent harness](scripts/identity.py) ran on an arm64 Darwin CPU with Python 3.11.6 and seed 20261214. The 16 quadrants contain 4,096 scale-specific groups of $G=8$ and 32,768 responses. The 1,000-prompt test panel had zero ID or normalized prompt hash overlap with train. No model was trained or evaluated here. No Lean check was run.

Each row compares explicit response sums with count formulas over all 4,096 groups. Errors are nonnegative absolute mass differences, smaller is better. These are exhaustive comparisons, so no bootstrap interval applies. “All” ignores truncation. “Admitted” applies the released mask.

| Baseline and divisor | Admitted max | Admitted mean | All max | All mean |
|---|---:|---:|---:|---:|
| Mean, raw | 0 | 0 | 0 | 0 |
| Mean, population SD | 8.881784197001252e-16 | 7.535205098774256e-17 | 8.881784197001252e-16 | 1.0321604682062e-16 |
| Mean, sample SD | 8.881784197001252e-16 | 7.209944447028604e-17 | 8.881784197001252e-16 | 2.625937661759892e-16 |
| LOO, raw | 4.440892098500626e-16 | 4.954803928258755e-17 | 4.440892098500626e-16 | 6.581107186987012e-17 |
| LOO, population SD | 1.77635683940025e-15 | 1.605703417451032e-16 | 1.77635683940025e-15 | 1.162264728904461e-16 |
| LOO, sample SD | 1.77635683940025e-15 | 1.64473469566051e-16 | 1.77635683940025e-15 | 1.561251128379126e-16 |

Exact binomial summation over all success counts at 101 rates $p=j/100$ gave maximum and mean absolute expectation errors of 1.332267629550188e-15 and 3.204257541368645e-16 for LOO, and 1.77635683940025e-15 and 3.025632549782914e-16 for the mean. All identity errors were below the frozen 1e-9 threshold.

| Comparison across 16 quadrants | Max absolute error | Mean absolute error |
|---|---:|---:|
| Mean ρ vs mechanism | 0 | 0 |
| Mean H vs mechanism | 0 | 0 |
| LOO ρ vs sensitivity | 8.881784197001252e-16 | 1.665334536937735e-16 |
| LOO H vs sensitivity | 1.110223024625157e-16 | 1.301042606982605e-17 |
| LOO ρ vs mechanism | 4.402181517000685 | 1.819542719247812 |

## Released quadrants (numerically checked)

Each row covers 256 train prompts. HH, HL, LH and LL cross high or low mixed-group availability with high or low admission. With prompt mass $m_i$ and generated token count $t_i$, ρ is total mass per million generated tokens. H is $(\sum m_i)^2/(n\sum m_i^2)$, or zero if no prompt carries mass. Empty is the fraction with zero mass. H and empty lie in $[0,1]$. Higher H means broader coverage, lower empty means fewer wasted groups. Densities and rates are nonnegative and higher means more signal. Pooled mass/token weights by tokens, while macro averages $m_i/t_i$ equally over prompts. Both rate columns use the mean baseline. The [log](logs/identity.txt) also gives LOO rates and token totals. These are fixed quadrant summaries with no sampling intervals.

| Scale | Cell | Mean ρ | LOO ρ | H | Empty | Pooled mass/token | Macro mass/token |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.7B | HH | 24.793397 | 28.335311 | 0.621485 | 0.29687500 | 2.479339678e-05 | 3.315799532e-05 |
| 1.7B | HL | 11.830858 | 13.520980 | 0.602541 | 0.32421875 | 1.183085772e-05 | 1.332393403e-05 |
| 1.7B | LH | 7.017500 | 8.020000 | 0.201370 | 0.75781250 | 7.017499688e-06 | 1.776523593e-05 |
| 1.7B | LL | 3.371315 | 3.852931 | 0.144680 | 0.83203125 | 3.371314774e-06 | 8.161038142e-06 |
| 4B | HH | 30.815271 | 35.217452 | 0.743944 | 0.14453125 | 3.081527062e-05 | 4.608436771e-05 |
| 4B | HL | 17.883267 | 20.438019 | 0.754396 | 0.16406250 | 1.788326681e-05 | 2.020864466e-05 |
| 4B | LH | 4.040989 | 4.618273 | 0.125285 | 0.85546875 | 4.040988642e-06 | 5.664916218e-06 |
| 4B | LL | 1.940889 | 2.218159 | 0.106505 | 0.87890625 | 1.940888727e-06 | 4.404948393e-06 |
| 8B | HH | 28.380363 | 32.434701 | 0.781299 | 0.10937500 | 2.838036323e-05 | 3.969128455e-05 |
| 8B | HL | 17.594805 | 20.108349 | 0.783010 | 0.15625000 | 1.759480495e-05 | 1.927381041e-05 |
| 8B | LH | 5.184276 | 5.924887 | 0.180484 | 0.78906250 | 5.184275959e-06 | 8.699778665e-06 |
| 8B | LL | 1.989295 | 2.273480 | 0.113955 | 0.87109375 | 1.989295306e-06 | 3.219937497e-06 |
| 14B | HH | 25.486175 | 29.127057 | 0.743353 | 0.17968750 | 2.548617499e-05 | 3.541607352e-05 |
| 14B | HL | 16.300004 | 18.628576 | 0.775935 | 0.14843750 | 1.630000443e-05 | 1.752286811e-05 |
| 14B | LH | 4.589281 | 5.244893 | 0.183102 | 0.78125000 | 4.589281036e-06 | 5.778646714e-06 |
| 14B | LL | 2.571101 | 2.938401 | 0.148945 | 0.83593750 | 2.571100910e-06 | 2.757511423e-06 |

**Analytical.** Multiplying every mass by $8/7$ converts the mean baseline to LOO. The factor cancels from H and from any ratio of densities between sets at this group size. It also preserves the empty fraction.

## Limits of the sampler comparison (numerically checked and analytical)

The [pool inventory](logs/inventory.txt) triggered the stop rule at all scales. Uniform, top-k, IGW and Exp3.S each have zero draws. The planned 1,000 sets per method per scale, quadrant comparisons and 95% bootstrap intervals were therefore unavailable. The requirement that one of top-k or IGW reach at least 1.5× uniform with its lower confidence limit above 1 everywhere remains **NOT_ESTABLISHED**. Even a complete static, oblivious replay would hold the starting policy fixed. It could measure signal and coverage under those probes, but could not by itself predict held-out utility after RL.
