# Candidate-order robustness

Full-qrels nDCG@10 on the authors' candidate pools. Original order is compared
with the mean of shuffle seeds 1–3. Each dataset uses queries successfully
completed by all three models in every required order. N is the matched query count.
Gains are CapCal minus baseline. Gain change is shuffled gain minus original gain.
Macro means weight the ten datasets equally. Scores and gains use the 0–1 scale.

The CSV also contains pool-restricted scoring, the five-shuffle Qwen3-0.6B analysis,
and query-bootstrap confidence intervals. Intervals condition on the observed
shuffles and resample queries from the fixed evaluation sample.

## Qwen3-0.6B

| Dataset | N | Original base | Original CapCal | Original gain | Shuffled base | Shuffled CapCal | Shuffled gain | Gain change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DL19 | 43 | 0.2997 | 0.3302 | +0.0305 | 0.2818 | 0.3128 | +0.0310 | +0.0005 |
| DL20 | 54 | 0.1638 | 0.1918 | +0.0280 | 0.1496 | 0.1770 | +0.0274 | -0.0006 |
| DL21 | 53 | 0.4269 | 0.4540 | +0.0271 | 0.4120 | 0.4638 | +0.0518 | +0.0247 |
| DL22 | 76 | 0.2520 | 0.2783 | +0.0263 | 0.2332 | 0.2598 | +0.0266 | +0.0004 |
| DL23 | 82 | 0.2778 | 0.2944 | +0.0166 | 0.2379 | 0.2701 | +0.0322 | +0.0156 |
| TREC-COVID | 50 | 0.5267 | 0.5535 | +0.0268 | 0.5237 | 0.5582 | +0.0345 | +0.0077 |
| Climate-FEVER | 250 | 0.0936 | 0.1133 | +0.0197 | 0.0830 | 0.1031 | +0.0201 | +0.0004 |
| NFCorpus | 250 | 0.2704 | 0.2735 | +0.0031 | 0.2343 | 0.2362 | +0.0020 | -0.0011 |
| ArguAna | 249 | 0.0942 | 0.2393 | +0.1451 | 0.1680 | 0.1768 | +0.0089 | -0.1362 |
| FiQA | 250 | 0.1309 | 0.1700 | +0.0391 | 0.1051 | 0.1331 | +0.0280 | -0.0111 |
| Macro mean | — | 0.2536 | 0.2898 | +0.0362 | 0.2429 | 0.2691 | +0.0262 | -0.0100 |

## Qwen2.5-7B-Instruct

| Dataset | N | Original base | Original CapCal | Original gain | Shuffled base | Shuffled CapCal | Shuffled gain | Gain change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DL19 | 43 | 0.3942 | 0.3922 | -0.0020 | 0.3951 | 0.3960 | +0.0010 | +0.0029 |
| DL20 | 54 | 0.2209 | 0.2167 | -0.0041 | 0.2147 | 0.2178 | +0.0030 | +0.0072 |
| DL21 | 53 | 0.5457 | 0.5549 | +0.0093 | 0.5376 | 0.5378 | +0.0002 | -0.0091 |
| DL22 | 76 | 0.3156 | 0.3208 | +0.0051 | 0.3078 | 0.3164 | +0.0086 | +0.0035 |
| DL23 | 82 | 0.3229 | 0.3307 | +0.0079 | 0.3324 | 0.3386 | +0.0063 | -0.0016 |
| TREC-COVID | 50 | 0.6494 | 0.6674 | +0.0180 | 0.6386 | 0.6529 | +0.0144 | -0.0036 |
| Climate-FEVER | 250 | 0.1059 | 0.1114 | +0.0055 | 0.1220 | 0.1331 | +0.0111 | +0.0055 |
| NFCorpus | 250 | 0.3060 | 0.3118 | +0.0058 | 0.3043 | 0.3113 | +0.0070 | +0.0012 |
| ArguAna | 249 | 0.2410 | 0.2234 | -0.0176 | 0.1829 | 0.1814 | -0.0015 | +0.0162 |
| FiQA | 250 | 0.1883 | 0.2145 | +0.0262 | 0.2095 | 0.2223 | +0.0127 | -0.0135 |
| Macro mean | — | 0.3290 | 0.3344 | +0.0054 | 0.3245 | 0.3308 | +0.0063 | +0.0009 |

## Qwen3-8B

| Dataset | N | Original base | Original CapCal | Original gain | Shuffled base | Shuffled CapCal | Shuffled gain | Gain change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DL19 | 43 | 0.3749 | 0.4017 | +0.0268 | 0.3862 | 0.3995 | +0.0133 | -0.0135 |
| DL20 | 54 | 0.2246 | 0.2329 | +0.0082 | 0.2223 | 0.2269 | +0.0046 | -0.0036 |
| DL21 | 53 | 0.5422 | 0.5582 | +0.0161 | 0.5503 | 0.5697 | +0.0195 | +0.0034 |
| DL22 | 76 | 0.3026 | 0.3139 | +0.0113 | 0.3110 | 0.3268 | +0.0158 | +0.0045 |
| DL23 | 82 | 0.3528 | 0.3592 | +0.0064 | 0.3453 | 0.3567 | +0.0114 | +0.0050 |
| TREC-COVID | 50 | 0.6427 | 0.6530 | +0.0103 | 0.6381 | 0.6790 | +0.0409 | +0.0306 |
| Climate-FEVER | 250 | 0.1283 | 0.1469 | +0.0186 | 0.1354 | 0.1510 | +0.0156 | -0.0029 |
| NFCorpus | 250 | 0.3091 | 0.3145 | +0.0054 | 0.3021 | 0.3138 | +0.0118 | +0.0064 |
| ArguAna | 249 | 0.2576 | 0.2637 | +0.0061 | 0.1821 | 0.2095 | +0.0274 | +0.0213 |
| FiQA | 250 | 0.2089 | 0.2260 | +0.0171 | 0.2026 | 0.2221 | +0.0195 | +0.0023 |
| Macro mean | — | 0.3344 | 0.3470 | +0.0126 | 0.3275 | 0.3455 | +0.0180 | +0.0053 |
