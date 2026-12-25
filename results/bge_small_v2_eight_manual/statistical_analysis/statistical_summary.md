# Eight-manual BGE statistical analysis

## Test design

- Paired blocks: 160 unique question IDs across eight manuals.
- Strategies: fixed_size, recursive, semantic, structure, logical_unit, and logical_unit_v2.
- Metrics: Evidence Coverage@K, Evidence Hit@K, MRR@K, nDCG@K, and GNCDCG@K.
- K values: 1, 3, 5, and 10.
- Friedman test: six matched strategy columns.
- Post-hoc tests: two-sided paired Wilcoxon signed-rank tests for all 15 strategy pairs.
- Holm correction: one family covers all 300 pairwise p-values; a separate family covers the 20 Friedman omnibus p-values.
- Kendall's W: calculated from each Friedman statistic.

## Friedman results

| Metric | K | Statistic | Raw p | Holm p | Kendall W | Significant after Holm |
|---|---:|---:|---:|---:|---:|---|
| Evidence Coverage@K | 1 | 78.4124 | 1.8025e-15 | 9.01248e-15 | 0.0980155 | yes |
| Evidence Coverage@K | 3 | 198.476 | 6.01649e-41 | 9.62638e-40 | 0.248095 | yes |
| Evidence Coverage@K | 5 | 264.398 | 4.46489e-55 | 8.48329e-54 | 0.330498 | yes |
| Evidence Coverage@K | 10 | 321.766 | 2.08764e-67 | 4.17528e-66 | 0.402207 | yes |
| Evidence Hit@K | 1 | 67.1133 | 4.0815e-13 | 1.6326e-12 | 0.0838917 | yes |
| Evidence Hit@K | 3 | 156.53 | 5.43178e-32 | 5.97496e-31 | 0.195663 | yes |
| Evidence Hit@K | 5 | 203.906 | 4.14736e-42 | 7.05051e-41 | 0.254882 | yes |
| Evidence Hit@K | 10 | 213.655 | 3.39487e-44 | 6.11077e-43 | 0.267069 | yes |
| MRR@K | 1 | 39.4444 | 1.93259e-07 | 1.93259e-07 | 0.0493056 | yes |
| MRR@K | 3 | 81.6728 | 3.7477e-16 | 2.24862e-15 | 0.102091 | yes |
| MRR@K | 5 | 100.472 | 4.2028e-20 | 2.94196e-19 | 0.12559 | yes |
| MRR@K | 10 | 109.34 | 5.64901e-22 | 4.5192e-21 | 0.136675 | yes |
| nDCG@K | 1 | 49.9175 | 1.44073e-09 | 4.32218e-09 | 0.0623969 | yes |
| nDCG@K | 3 | 134.775 | 2.30645e-27 | 2.07581e-26 | 0.168468 | yes |
| nDCG@K | 5 | 159.098 | 1.54107e-32 | 1.84928e-31 | 0.198872 | yes |
| nDCG@K | 10 | 171.57 | 3.37298e-35 | 4.72217e-34 | 0.214463 | yes |
| GNCDCG@K | 1 | 49.9175 | 1.44073e-09 | 4.32218e-09 | 0.0623969 | yes |
| GNCDCG@K | 3 | 138.711 | 3.36302e-28 | 3.36302e-27 | 0.173388 | yes |
| GNCDCG@K | 5 | 164.809 | 9.33924e-34 | 1.2141e-32 | 0.206011 | yes |
| GNCDCG@K | 10 | 174.421 | 8.3087e-36 | 1.2463e-34 | 0.218027 | yes |

## Significant pairwise comparisons

| Metric | K | Strategy A | Strategy B | Wilcoxon W | Raw p | Holm p |
|---|---:|---|---|---:|---:|---:|
| Evidence Coverage@K | 1 | fixed_size | semantic | 1725 | 3.72587e-09 | 8.34595e-07 |
| Evidence Coverage@K | 1 | recursive | semantic | 2057 | 4.14256e-07 | 8.82366e-05 |
| Evidence Coverage@K | 1 | semantic | structure | 1199.5 | 5.3303e-10 | 1.21531e-07 |
| Evidence Coverage@K | 1 | semantic | logical_unit | 2062 | 2.53833e-08 | 5.55894e-06 |
| Evidence Coverage@K | 1 | semantic | logical_unit_v2 | 1731 | 6.9249e-10 | 1.57195e-07 |
| Evidence Coverage@K | 3 | fixed_size | semantic | 890 | 8.85183e-16 | 2.34574e-13 |
| Evidence Coverage@K | 3 | recursive | semantic | 704 | 1.80935e-16 | 5.0481e-14 |
| Evidence Coverage@K | 3 | semantic | structure | 478 | 4.52053e-17 | 1.29739e-14 |
| Evidence Coverage@K | 3 | semantic | logical_unit | 1020.5 | 1.80253e-15 | 4.74065e-13 |
| Evidence Coverage@K | 3 | semantic | logical_unit_v2 | 832.5 | 1.16423e-15 | 3.07357e-13 |
| Evidence Coverage@K | 5 | fixed_size | semantic | 772 | 1.68293e-16 | 4.7122e-14 |
| Evidence Coverage@K | 5 | recursive | semantic | 267 | 3.26458e-19 | 9.72846e-17 |
| Evidence Coverage@K | 5 | semantic | structure | 384 | 3.95763e-17 | 1.1398e-14 |
| Evidence Coverage@K | 5 | semantic | logical_unit | 280 | 2.64519e-19 | 7.9091e-17 |
| Evidence Coverage@K | 5 | semantic | logical_unit_v2 | 655 | 2.72148e-17 | 7.89228e-15 |
| Evidence Coverage@K | 10 | fixed_size | semantic | 316.5 | 2.89146e-18 | 8.58763e-16 |
| Evidence Coverage@K | 10 | recursive | semantic | 418.5 | 4.87459e-17 | 1.39413e-14 |
| Evidence Coverage@K | 10 | semantic | structure | 142.5 | 8.86931e-18 | 2.59871e-15 |
| Evidence Coverage@K | 10 | semantic | logical_unit | 138.5 | 2.5134e-19 | 7.5402e-17 |
| Evidence Coverage@K | 10 | semantic | logical_unit_v2 | 278 | 3.60692e-18 | 1.06765e-15 |
| Evidence Hit@K | 1 | fixed_size | semantic | 1380.5 | 9.68558e-09 | 2.13083e-06 |
| Evidence Hit@K | 1 | recursive | semantic | 1651 | 5.50027e-07 | 0.000116606 |
| Evidence Hit@K | 1 | semantic | structure | 910 | 1.77955e-09 | 4.00399e-07 |
| Evidence Hit@K | 1 | semantic | logical_unit | 1715 | 3.69082e-08 | 8.04599e-06 |
| Evidence Hit@K | 1 | semantic | logical_unit_v2 | 1586 | 6.20803e-09 | 1.37818e-06 |
| Evidence Hit@K | 3 | fixed_size | semantic | 836.5 | 5.98454e-14 | 1.48417e-11 |
| Evidence Hit@K | 3 | recursive | semantic | 612.5 | 3.73849e-14 | 9.34622e-12 |
| Evidence Hit@K | 3 | semantic | structure | 490 | 6.23016e-15 | 1.62607e-12 |
| Evidence Hit@K | 3 | semantic | logical_unit | 940 | 4.44114e-14 | 1.10584e-11 |
| Evidence Hit@K | 3 | semantic | logical_unit_v2 | 729 | 7.89271e-14 | 1.9495e-11 |
| Evidence Hit@K | 5 | fixed_size | semantic | 723 | 2.92258e-14 | 7.33568e-12 |
| Evidence Hit@K | 5 | recursive | semantic | 246 | 2.4557e-16 | 6.77774e-14 |
| Evidence Hit@K | 5 | semantic | structure | 376.5 | 2.0332e-14 | 5.18467e-12 |
| Evidence Hit@K | 5 | semantic | logical_unit | 123 | 3.50498e-17 | 1.01294e-14 |
| Evidence Hit@K | 5 | semantic | logical_unit_v2 | 602.5 | 5.06407e-15 | 1.32679e-12 |
| Evidence Hit@K | 10 | fixed_size | semantic | 255 | 2.3347e-14 | 5.90678e-12 |
| Evidence Hit@K | 10 | recursive | semantic | 388.5 | 1.15183e-12 | 2.77591e-10 |
| Evidence Hit@K | 10 | semantic | structure | 132.5 | 5.39161e-13 | 1.30477e-10 |
| Evidence Hit@K | 10 | semantic | logical_unit | 128.5 | 9.25992e-15 | 2.40758e-12 |
| Evidence Hit@K | 10 | semantic | logical_unit_v2 | 258 | 1.06706e-13 | 2.60361e-11 |
| MRR@K | 1 | fixed_size | semantic | 1683.5 | 4.85347e-06 | 0.000994961 |
| MRR@K | 1 | semantic | structure | 1335 | 3.73165e-06 | 0.00076872 |
| MRR@K | 1 | semantic | logical_unit | 2150.5 | 3.75358e-05 | 0.00765729 |
| MRR@K | 1 | semantic | logical_unit_v2 | 1778 | 1.90126e-06 | 0.000397362 |
| MRR@K | 3 | fixed_size | semantic | 1684 | 1.8333e-10 | 4.25326e-08 |
| MRR@K | 3 | recursive | semantic | 2117 | 6.475e-09 | 1.43097e-06 |
| MRR@K | 3 | semantic | structure | 1417 | 8.82162e-11 | 2.05544e-08 |
| MRR@K | 3 | semantic | logical_unit | 2119 | 5.03028e-09 | 1.12175e-06 |
| MRR@K | 3 | semantic | logical_unit_v2 | 1822.5 | 1.19942e-09 | 2.71068e-07 |
| MRR@K | 5 | fixed_size | semantic | 1793 | 2.47826e-11 | 5.87348e-09 |
| MRR@K | 5 | recursive | semantic | 2103 | 2.97184e-10 | 6.80551e-08 |
| MRR@K | 5 | semantic | structure | 1474.5 | 8.59266e-12 | 2.04505e-09 |
| MRR@K | 5 | semantic | logical_unit | 2052.5 | 2.25666e-10 | 5.21288e-08 |
| MRR@K | 5 | semantic | logical_unit_v2 | 1912.5 | 5.79755e-11 | 1.36242e-08 |
| MRR@K | 10 | fixed_size | semantic | 1877.5 | 4.95542e-12 | 1.18434e-09 |
| MRR@K | 10 | recursive | semantic | 2197.5 | 2.61299e-10 | 6.00988e-08 |
| MRR@K | 10 | semantic | structure | 1573 | 4.42637e-12 | 1.06233e-09 |
| MRR@K | 10 | semantic | logical_unit | 2109 | 6.10259e-11 | 1.42801e-08 |
| MRR@K | 10 | semantic | logical_unit_v2 | 1985 | 2.94648e-11 | 6.95369e-09 |
| nDCG@K | 1 | fixed_size | semantic | 1874 | 1.32818e-06 | 0.000278918 |
| nDCG@K | 1 | recursive | semantic | 2200 | 4.48298e-05 | 0.00910046 |
| nDCG@K | 1 | semantic | structure | 1299 | 1.71863e-07 | 3.72944e-05 |
| nDCG@K | 1 | semantic | logical_unit | 2106.5 | 2.12334e-06 | 0.000441654 |
| nDCG@K | 1 | semantic | logical_unit_v2 | 1854 | 2.6617e-07 | 5.72266e-05 |
| nDCG@K | 3 | fixed_size | semantic | 1682 | 1.6128e-13 | 3.9191e-11 |
| nDCG@K | 3 | recursive | semantic | 1481.5 | 1.42613e-14 | 3.65089e-12 |
| nDCG@K | 3 | semantic | structure | 967.5 | 1.38894e-16 | 3.90292e-14 |
| nDCG@K | 3 | semantic | logical_unit | 1692 | 8.35262e-14 | 2.04639e-11 |
| nDCG@K | 3 | semantic | logical_unit_v2 | 1489 | 2.5349e-14 | 6.38796e-12 |
| nDCG@K | 5 | fixed_size | semantic | 1657 | 1.05672e-14 | 2.72634e-12 |
| nDCG@K | 5 | recursive | semantic | 1275 | 6.12435e-17 | 1.73931e-14 |
| nDCG@K | 5 | semantic | structure | 999 | 1.59411e-17 | 4.63885e-15 |
| nDCG@K | 5 | semantic | logical_unit | 1421.5 | 3.24378e-16 | 8.79064e-14 |
| nDCG@K | 5 | semantic | logical_unit_v2 | 1399.5 | 2.88182e-16 | 7.89619e-14 |
| nDCG@K | 10 | fixed_size | semantic | 1585.5 | 7.27061e-16 | 1.93398e-13 |
| nDCG@K | 10 | recursive | semantic | 1467.5 | 3.65972e-16 | 9.84465e-14 |
| nDCG@K | 10 | semantic | structure | 1028.5 | 5.22798e-18 | 1.53703e-15 |
| nDCG@K | 10 | semantic | logical_unit | 1542.5 | 4.52532e-16 | 1.21279e-13 |
| nDCG@K | 10 | semantic | logical_unit_v2 | 1456.5 | 2.1776e-16 | 6.03195e-14 |
| GNCDCG@K | 1 | fixed_size | semantic | 1873 | 1.31564e-06 | 0.0002776 |
| GNCDCG@K | 1 | recursive | semantic | 2201 | 4.5198e-05 | 0.00913 |
| GNCDCG@K | 1 | semantic | structure | 1301 | 1.75546e-07 | 3.79179e-05 |
| GNCDCG@K | 1 | semantic | logical_unit | 2108.5 | 2.1627e-06 | 0.000447678 |
| GNCDCG@K | 1 | semantic | logical_unit_v2 | 1855 | 2.68829e-07 | 5.75294e-05 |
| GNCDCG@K | 3 | fixed_size | semantic | 1452 | 9.5211e-15 | 2.46596e-12 |
| GNCDCG@K | 3 | recursive | semantic | 1475.5 | 1.31525e-14 | 3.38019e-12 |
| GNCDCG@K | 3 | semantic | structure | 961.5 | 1.27262e-16 | 3.58879e-14 |
| GNCDCG@K | 3 | semantic | logical_unit | 1690 | 8.13707e-14 | 2.00172e-11 |
| GNCDCG@K | 3 | semantic | logical_unit_v2 | 1479 | 2.21698e-14 | 5.63112e-12 |
| GNCDCG@K | 5 | fixed_size | semantic | 1382.5 | 2.84757e-16 | 7.83082e-14 |
| GNCDCG@K | 5 | recursive | semantic | 1272 | 5.86324e-17 | 1.67102e-14 |
| GNCDCG@K | 5 | semantic | structure | 993 | 1.45792e-17 | 4.25711e-15 |
| GNCDCG@K | 5 | semantic | logical_unit | 1416.5 | 3.0217e-16 | 8.21903e-14 |
| GNCDCG@K | 5 | semantic | logical_unit_v2 | 1401.5 | 2.96486e-16 | 8.09408e-14 |
| GNCDCG@K | 10 | fixed_size | semantic | 1420 | 8.01196e-17 | 2.26739e-14 |
| GNCDCG@K | 10 | recursive | semantic | 1462.5 | 3.40997e-16 | 9.20692e-14 |
| GNCDCG@K | 10 | semantic | structure | 1023.5 | 4.84928e-18 | 1.43054e-15 |
| GNCDCG@K | 10 | semantic | logical_unit | 1546.5 | 4.78722e-16 | 1.27819e-13 |
| GNCDCG@K | 10 | semantic | logical_unit_v2 | 1455.5 | 2.14683e-16 | 5.96818e-14 |

## Interpretation limits

- These are paired results for the observed 160-question set.
- The tests do not establish universal strategy superiority.
- Kendall's W interpretation bands are heuristic.
- Wilcoxon results can be affected by ties and many zero differences.
