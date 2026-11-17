### Priors: distance from uniform (total variation)

| model                 |   TV placeholder |   TV shuffle (arithmetic) |   TV shuffle (geometric) | top shuffle letters    | top placeholder letters   |
|:----------------------|-----------------:|--------------------------:|-------------------------:|:-----------------------|:--------------------------|
| first-zephyr-7b       |            0.454 |                     0.087 |                    0.444 | A 0.09, B 0.08, C 0.06 | A 0.33, B 0.16, D 0.09    |
| debiasfirst-zephyr-7b |            0.218 |                     0.034 |                    0.138 | S 0.06, B 0.06, T 0.05 | K 0.11, J 0.09, A 0.09    |
| zephyr-7b-beta        |            0.456 |                     0.707 |                    0.948 | B 0.76, D 0.03, C 0.03 | M 0.23, S 0.13, P 0.12    |

### RQ6 main runs, pool nDCG@10, mean over DL19-DL23

| model                 | method           |   mean nDCG@10 |   vs base |   p vs base |   datasets sig. (Holm) |   vs placeholder |   p vs placeholder |
|:----------------------|:-----------------|---------------:|----------:|------------:|-----------------------:|-----------------:|-------------------:|
| first-zephyr-7b       | base             |         0.7335 |  nan      |    nan      |                    nan |         nan      |           nan      |
| first-zephyr-7b       | placeholder      |         0.6153 |   -0.1182 |      0.0025 |                      5 |         nan      |           nan      |
| first-zephyr-7b       | shuffle-subtract |         0.645  |   -0.0885 |      0.0008 |                      5 |           0.0296 |             0.0574 |
| first-zephyr-7b       | shuffle-divide   |         0.7429 |    0.0095 |      0.1189 |                      0 |           0.1276 |             0.0016 |
| debiasfirst-zephyr-7b | base             |         0.7547 |  nan      |    nan      |                    nan |         nan      |           nan      |
| debiasfirst-zephyr-7b | placeholder      |         0.715  |   -0.0397 |      0.0017 |                      4 |         nan      |           nan      |
| debiasfirst-zephyr-7b | shuffle-subtract |         0.7267 |   -0.028  |      0.0155 |                      3 |           0.0117 |             0.0191 |
| debiasfirst-zephyr-7b | shuffle-divide   |         0.7529 |   -0.0018 |      0.0869 |                      0 |           0.0379 |             0.0016 |
| zephyr-7b-beta        | base             |         0.5167 |  nan      |    nan      |                    nan |         nan      |           nan      |
| zephyr-7b-beta        | placeholder      |         0.4972 |   -0.0194 |      0.0807 |                      1 |         nan      |           nan      |
| zephyr-7b-beta        | shuffle-subtract |         0.4932 |   -0.0234 |      0.2441 |                      1 |          -0.004  |             0.8562 |
| zephyr-7b-beta        | shuffle-divide   |         0.544  |    0.0274 |      0.2461 |                      2 |           0.0468 |             0.1074 |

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
