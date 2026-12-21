### Controlled position test | nDCG@10 of the relevant passage, 20 positions

| model                 | method          |   queries |   mean |   worst_position |    min |   best_position |    max |   spread |   friedman_p |   delta_vs_base |   p_vs_base |
|:----------------------|:----------------|----------:|-------:|-----------------:|-------:|----------------:|-------:|---------:|-------------:|----------------:|------------:|
| first-zephyr-7b       | base            |       163 | 0.8222 |               20 | 0.7827 |               1 | 0.9299 |   0.1472 |            0 |        nan      |    nan      |
| first-zephyr-7b       | capcal-adaptive |       163 | 0.807  |                5 | 0.7624 |              11 | 0.8466 |   0.0842 |            0 |         -0.0152 |      0.0046 |
| first-zephyr-7b       | capcal-fixed    |       163 | 0.7898 |                8 | 0.738  |              17 | 0.8542 |   0.1162 |            0 |         -0.0324 |      0      |
| debiasfirst-zephyr-7b | base            |       163 | 0.866  |               12 | 0.853  |               1 | 0.897  |   0.0439 |            0 |        nan      |    nan      |
| debiasfirst-zephyr-7b | capcal-adaptive |       163 | 0.847  |               11 | 0.7961 |               2 | 0.9085 |   0.1124 |            0 |         -0.019  |      0.0001 |
| debiasfirst-zephyr-7b | capcal-fixed    |       163 | 0.8351 |               11 | 0.7751 |               2 | 0.9166 |   0.1415 |            0 |         -0.0309 |      0      |
| zephyr-7b-beta        | base            |       163 | 0.3933 |               14 | 0.1562 |               2 | 0.9844 |   0.8282 |            0 |        nan      |    nan      |
| zephyr-7b-beta        | capcal-adaptive |       163 | 0.3606 |               13 | 0.0982 |               2 | 0.9848 |   0.8866 |            0 |         -0.0327 |      0      |
| zephyr-7b-beta        | capcal-fixed    |       163 | 0.3483 |               13 | 0.0836 |               2 | 0.9841 |   0.9005 |            0 |         -0.045  |      0      |
