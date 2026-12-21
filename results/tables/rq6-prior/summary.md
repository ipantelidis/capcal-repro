### Priors: distance from uniform (total variation)

| model                 |   TV placeholder |   TV shuffle (arithmetic) |   TV shuffle (geometric) | top shuffle letters    | top placeholder letters   |
|:----------------------|-----------------:|--------------------------:|-------------------------:|:-----------------------|:--------------------------|
| first-zephyr-7b       |            0.521 |                     0.087 |                    0.444 | A 0.09, B 0.08, C 0.06 | T 0.33, A 0.20, B 0.13    |
| debiasfirst-zephyr-7b |            0.445 |                     0.034 |                    0.138 | S 0.06, B 0.06, T 0.05 | T 0.46, A 0.08, K 0.06    |
| zephyr-7b-beta        |            0.33  |                     0.707 |                    0.948 | B 0.76, D 0.03, C 0.03 | M 0.15, L 0.13, S 0.11    |

### RQ6 main runs, pool nDCG@10, mean over datasets

| model                 | method           |   datasets |   mean nDCG@10 |   vs base |   p vs base |   datasets sig. (Holm) |   vs placeholder |   p vs placeholder |
|:----------------------|:-----------------|-----------:|---------------:|----------:|------------:|-----------------------:|-----------------:|-------------------:|
| first-zephyr-7b       | base             |         10 |         0.585  |  nan      |    nan      |                    nan |         nan      |           nan      |
| first-zephyr-7b       | placeholder      |         10 |         0.4664 |   -0.1186 |      0.0001 |                     10 |         nan      |           nan      |
| first-zephyr-7b       | shuffle-subtract |         10 |         0.4957 |   -0.0894 |      0      |                     10 |           0.0293 |             0.0809 |
| first-zephyr-7b       | shuffle-divide   |         10 |         0.5672 |   -0.0179 |      0.1388 |                      4 |           0.1008 |             0.0003 |
| debiasfirst-zephyr-7b | base             |         10 |         0.5412 |  nan      |    nan      |                    nan |         nan      |           nan      |
| debiasfirst-zephyr-7b | placeholder      |         10 |         0.5188 |   -0.0224 |      0.0227 |                      6 |         nan      |           nan      |
| debiasfirst-zephyr-7b | shuffle-subtract |         10 |         0.5181 |   -0.0231 |      0.0013 |                      5 |          -0.0007 |             0.8969 |
| debiasfirst-zephyr-7b | shuffle-divide   |         10 |         0.5375 |   -0.0037 |      0.0105 |                      2 |           0.0187 |             0.0495 |
| zephyr-7b-beta        | base             |         10 |         0.4211 |  nan      |    nan      |                    nan |         nan      |           nan      |
| zephyr-7b-beta        | placeholder      |         10 |         0.43   |    0.0089 |      0.4604 |                      4 |         nan      |           nan      |
| zephyr-7b-beta        | shuffle-subtract |         10 |         0.3729 |   -0.0483 |      0.0123 |                      5 |          -0.0571 |             0.0284 |
| zephyr-7b-beta        | shuffle-divide   |         10 |         0.3866 |   -0.0346 |      0.1852 |                      7 |          -0.0434 |             0.221  |

### Ablation: prior vs correction (main runs)

| model                 | method                      |   datasets |   mean nDCG@10 |   vs base |   p vs base |   datasets sig. (Holm) |   vs placeholder |   p vs placeholder |
|:----------------------|:----------------------------|-----------:|---------------:|----------:|------------:|-----------------------:|-----------------:|-------------------:|
| first-zephyr-7b       | base                        |         10 |         0.585  |  nan      |    nan      |                    nan |         nan      |           nan      |
| first-zephyr-7b       | placeholder-divide          |         10 |         0.5659 |   -0.0192 |      0.1208 |                      4 |           0.0995 |             0.0003 |
| first-zephyr-7b       | placeholder-subtract a=0.25 |         10 |         0.4961 |   -0.0889 |      0.0002 |                     10 |           0.0297 |             0.0279 |
| first-zephyr-7b       | placeholder-subtract a=0.5  |         10 |         0.4773 |   -0.1078 |      0.0001 |                     10 |           0.0109 |             0.2153 |
| first-zephyr-7b       | placeholder-subtract a=1.0  |         10 |         0.4598 |   -0.1252 |      0      |                     10 |          -0.0065 |             0.2945 |
| first-zephyr-7b       | shuffle-subtract a=0.25     |         10 |         0.5201 |   -0.0649 |      0.0007 |                     10 |           0.0538 |             0.0115 |
| first-zephyr-7b       | shuffle-subtract a=0.5      |         10 |         0.505  |   -0.0801 |      0.0001 |                     10 |           0.0386 |             0.0471 |
| first-zephyr-7b       | shuffle-subtract a=1.0      |         10 |         0.4859 |   -0.0991 |      0      |                     10 |           0.0195 |             0.2665 |
| debiasfirst-zephyr-7b | base                        |         10 |         0.5412 |  nan      |    nan      |                    nan |         nan      |           nan      |
| debiasfirst-zephyr-7b | placeholder-divide          |         10 |         0.5441 |    0.0029 |      0.2903 |                      1 |           0.0253 |             0.0046 |
| debiasfirst-zephyr-7b | placeholder-subtract a=0.25 |         10 |         0.5162 |   -0.025  |      0.0079 |                      7 |          -0.0026 |             0.2263 |
| debiasfirst-zephyr-7b | placeholder-subtract a=0.5  |         10 |         0.5141 |   -0.0271 |      0.0096 |                      7 |          -0.0047 |             0.0129 |
| debiasfirst-zephyr-7b | placeholder-subtract a=1.0  |         10 |         0.5106 |   -0.0306 |      0.012  |                      6 |          -0.0081 |             0.0094 |
| debiasfirst-zephyr-7b | shuffle-subtract a=0.25     |         10 |         0.5151 |   -0.0261 |      0.0004 |                      5 |          -0.0037 |             0.4733 |
| debiasfirst-zephyr-7b | shuffle-subtract a=0.5      |         10 |         0.5114 |   -0.0298 |      0.0004 |                      7 |          -0.0073 |             0.1302 |
| debiasfirst-zephyr-7b | shuffle-subtract a=1.0      |         10 |         0.5101 |   -0.0311 |      0.0007 |                      7 |          -0.0086 |             0.0656 |
| zephyr-7b-beta        | base                        |         10 |         0.4211 |  nan      |    nan      |                    nan |         nan      |           nan      |
| zephyr-7b-beta        | placeholder-divide          |         10 |         0.4404 |    0.0193 |      0.2263 |                      5 |           0.0104 |             0.1896 |
| zephyr-7b-beta        | placeholder-subtract a=0.25 |         10 |         0.4186 |   -0.0026 |      0.7585 |                      3 |          -0.0114 |             0.0385 |
| zephyr-7b-beta        | placeholder-subtract a=0.5  |         10 |         0.4198 |   -0.0013 |      0.9023 |                      4 |          -0.0102 |             0.0299 |
| zephyr-7b-beta        | placeholder-subtract a=1.0  |         10 |         0.4201 |   -0.001  |      0.9367 |                      3 |          -0.0099 |             0.0218 |
| zephyr-7b-beta        | shuffle-subtract a=0.25     |         10 |         0.3926 |   -0.0286 |      0.0305 |                      6 |          -0.0374 |             0.0249 |
| zephyr-7b-beta        | shuffle-subtract a=0.5      |         10 |         0.3775 |   -0.0436 |      0.0082 |                      6 |          -0.0525 |             0.0096 |
| zephyr-7b-beta        | shuffle-subtract a=1.0      |         10 |         0.3627 |   -0.0584 |      0.0023 |                      6 |          -0.0673 |             0.0051 |

### Controlled position test, nDCG@10 of the relevant passage

| model                 | method           |   mean |   spread |   worst_position |   best_position |   friedman_p |   delta_vs_base |   p_vs_base |
|:----------------------|:-----------------|-------:|---------:|-----------------:|----------------:|-------------:|----------------:|------------:|
| first-zephyr-7b       | base             | 0.8222 |   0.1472 |               20 |               1 |       0      |        nan      |    nan      |
| first-zephyr-7b       | placeholder      | 0.807  |   0.0842 |                5 |              11 |       0      |         -0.0152 |      0.0046 |
| first-zephyr-7b       | shuffle-subtract | 0.8123 |   0.1275 |               10 |               1 |       0      |         -0.01   |      0.008  |
| first-zephyr-7b       | shuffle-divide   | 0.8376 |   0.0714 |               18 |               1 |       0      |          0.0153 |      0.0016 |
| debiasfirst-zephyr-7b | base             | 0.866  |   0.0439 |               12 |               1 |       0      |        nan      |    nan      |
| debiasfirst-zephyr-7b | placeholder      | 0.847  |   0.1124 |               11 |               2 |       0      |         -0.019  |      0.0001 |
| debiasfirst-zephyr-7b | shuffle-subtract | 0.8557 |   0.0546 |               11 |               1 |       0      |         -0.0103 |      0.0023 |
| debiasfirst-zephyr-7b | shuffle-divide   | 0.8674 |   0.0248 |                5 |               2 |       0.0003 |          0.0014 |      0.359  |
| zephyr-7b-beta        | base             | 0.3933 |   0.8282 |               14 |               2 |       0      |        nan      |    nan      |
| zephyr-7b-beta        | placeholder      | 0.3606 |   0.8866 |               13 |               2 |       0      |         -0.0327 |      0      |
| zephyr-7b-beta        | shuffle-subtract | 0.4133 |   0.6487 |               10 |               2 |       0      |          0.02   |      0      |
| zephyr-7b-beta        | shuffle-divide   | 0.4587 |   0.3426 |               13 |               2 |       0      |          0.0654 |      0      |

Stored-ranking mismatches (base / placeholder recomputed): 0
