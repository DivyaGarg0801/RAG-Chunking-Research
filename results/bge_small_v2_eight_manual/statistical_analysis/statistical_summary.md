# Eight-manual BGE statistical analysis

## Test design

- Paired blocks: 160 unique question IDs across eight manuals.
- Strategies: fixed_size, recursive, semantic, structure, logical_unit, and logical_unit_v2.
- Metrics: Evidence Coverage@K, Evidence Hit@K, MRR@K, nDCG@K, and GNCDCG@K.
- K values: 1, 3, 5, and 10.
- Friedman test: six matched strategy columns.
- Post-hoc tests: two-sided paired Wilcoxon signed-rank tests for all 15 strategy pairs.
- Holm correction: within each metric/K family of 15 pairwise p-values; a second Holm family covers the 20 Friedman omnibus p-values.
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
| Evidence Coverage@K | 1 | fixed_size | semantic | 1725 | 3.72587e-09 | 4.84363e-08 |
| Evidence Coverage@K | 1 | recursive | semantic | 2057 | 4.14256e-07 | 4.55682e-06 |
| Evidence Coverage@K | 1 | semantic | structure | 1199.5 | 5.3303e-10 | 7.99545e-09 |
| Evidence Coverage@K | 1 | semantic | logical_unit | 2062 | 2.53833e-08 | 3.04599e-07 |
| Evidence Coverage@K | 1 | semantic | logical_unit_v2 | 1731 | 6.9249e-10 | 9.69486e-09 |
| Evidence Coverage@K | 3 | fixed_size | semantic | 890 | 8.85183e-16 | 1.15074e-14 |
| Evidence Coverage@K | 3 | recursive | semantic | 704 | 1.80935e-16 | 2.5331e-15 |
| Evidence Coverage@K | 3 | semantic | structure | 478 | 4.52053e-17 | 6.78079e-16 |
| Evidence Coverage@K | 3 | semantic | logical_unit | 1020.5 | 1.80253e-15 | 1.98278e-14 |
| Evidence Coverage@K | 3 | semantic | logical_unit_v2 | 832.5 | 1.16423e-15 | 1.39708e-14 |
| Evidence Coverage@K | 5 | fixed_size | semantic | 772 | 1.68293e-16 | 1.85122e-15 |
| Evidence Coverage@K | 5 | recursive | semantic | 267 | 3.26458e-19 | 4.57042e-18 |
| Evidence Coverage@K | 5 | semantic | structure | 384 | 3.95763e-17 | 4.74915e-16 |
| Evidence Coverage@K | 5 | semantic | logical_unit | 280 | 2.64519e-19 | 3.96778e-18 |
| Evidence Coverage@K | 5 | semantic | logical_unit_v2 | 655 | 2.72148e-17 | 3.53792e-16 |
| Evidence Coverage@K | 10 | fixed_size | semantic | 316.5 | 2.89146e-18 | 4.04804e-17 |
| Evidence Coverage@K | 10 | recursive | semantic | 418.5 | 4.87459e-17 | 5.36205e-16 |
| Evidence Coverage@K | 10 | semantic | structure | 142.5 | 8.86931e-18 | 1.06432e-16 |
| Evidence Coverage@K | 10 | semantic | logical_unit | 138.5 | 2.5134e-19 | 3.7701e-18 |
| Evidence Coverage@K | 10 | semantic | logical_unit_v2 | 278 | 3.60692e-18 | 4.68899e-17 |
| Evidence Hit@K | 1 | fixed_size | semantic | 1380.5 | 9.68558e-09 | 1.25913e-07 |
| Evidence Hit@K | 1 | recursive | semantic | 1651 | 5.50027e-07 | 6.0503e-06 |
| Evidence Hit@K | 1 | semantic | structure | 910 | 1.77955e-09 | 2.66933e-08 |
| Evidence Hit@K | 1 | semantic | logical_unit | 1715 | 3.69082e-08 | 4.42898e-07 |
| Evidence Hit@K | 1 | semantic | logical_unit_v2 | 1586 | 6.20803e-09 | 8.69124e-08 |
| Evidence Hit@K | 3 | fixed_size | semantic | 836.5 | 5.98454e-14 | 7.18145e-13 |
| Evidence Hit@K | 3 | recursive | semantic | 612.5 | 3.73849e-14 | 5.23388e-13 |
| Evidence Hit@K | 3 | semantic | structure | 490 | 6.23016e-15 | 9.34524e-14 |
| Evidence Hit@K | 3 | semantic | logical_unit | 940 | 4.44114e-14 | 5.77348e-13 |
| Evidence Hit@K | 3 | semantic | logical_unit_v2 | 729 | 7.89271e-14 | 8.68198e-13 |
| Evidence Hit@K | 5 | fixed_size | semantic | 723 | 2.92258e-14 | 3.21484e-13 |
| Evidence Hit@K | 5 | recursive | semantic | 246 | 2.4557e-16 | 3.43799e-15 |
| Evidence Hit@K | 5 | semantic | structure | 376.5 | 2.0332e-14 | 2.43984e-13 |
| Evidence Hit@K | 5 | semantic | logical_unit | 123 | 3.50498e-17 | 5.25747e-16 |
| Evidence Hit@K | 5 | semantic | logical_unit_v2 | 602.5 | 5.06407e-15 | 6.58329e-14 |
| Evidence Hit@K | 10 | fixed_size | semantic | 255 | 2.3347e-14 | 3.26858e-13 |
| Evidence Hit@K | 10 | recursive | semantic | 388.5 | 1.15183e-12 | 1.26701e-11 |
| Evidence Hit@K | 10 | semantic | structure | 132.5 | 5.39161e-13 | 6.46994e-12 |
| Evidence Hit@K | 10 | semantic | logical_unit | 128.5 | 9.25992e-15 | 1.38899e-13 |
| Evidence Hit@K | 10 | semantic | logical_unit_v2 | 258 | 1.06706e-13 | 1.38717e-12 |
| MRR@K | 1 | fixed_size | semantic | 1683.5 | 4.85347e-06 | 6.30951e-05 |
| MRR@K | 1 | recursive | semantic | 2210 | 0.000548233 | 0.00603057 |
| MRR@K | 1 | semantic | structure | 1335 | 3.73165e-06 | 5.22431e-05 |
| MRR@K | 1 | semantic | logical_unit | 2150.5 | 3.75358e-05 | 0.000450429 |
| MRR@K | 1 | semantic | logical_unit_v2 | 1778 | 1.90126e-06 | 2.85188e-05 |
| MRR@K | 3 | fixed_size | semantic | 1684 | 1.8333e-10 | 2.56662e-09 |
| MRR@K | 3 | recursive | semantic | 2117 | 6.475e-09 | 7.1225e-08 |
| MRR@K | 3 | semantic | structure | 1417 | 8.82162e-11 | 1.32324e-09 |
| MRR@K | 3 | semantic | logical_unit | 2119 | 5.03028e-09 | 6.03634e-08 |
| MRR@K | 3 | semantic | logical_unit_v2 | 1822.5 | 1.19942e-09 | 1.55924e-08 |
| MRR@K | 5 | fixed_size | semantic | 1793 | 2.47826e-11 | 3.46957e-10 |
| MRR@K | 5 | recursive | semantic | 2103 | 2.97184e-10 | 3.26902e-09 |
| MRR@K | 5 | semantic | structure | 1474.5 | 8.59266e-12 | 1.2889e-10 |
| MRR@K | 5 | semantic | logical_unit | 2052.5 | 2.25666e-10 | 2.70799e-09 |
| MRR@K | 5 | semantic | logical_unit_v2 | 1912.5 | 5.79755e-11 | 7.53682e-10 |
| MRR@K | 10 | fixed_size | semantic | 1877.5 | 4.95542e-12 | 6.93758e-11 |
| MRR@K | 10 | recursive | semantic | 2197.5 | 2.61299e-10 | 2.87429e-09 |
| MRR@K | 10 | semantic | structure | 1573 | 4.42637e-12 | 6.63955e-11 |
| MRR@K | 10 | semantic | logical_unit | 2109 | 6.10259e-11 | 7.3231e-10 |
| MRR@K | 10 | semantic | logical_unit_v2 | 1985 | 2.94648e-11 | 3.83042e-10 |
| nDCG@K | 1 | fixed_size | semantic | 1874 | 1.32818e-06 | 1.72664e-05 |
| nDCG@K | 1 | recursive | semantic | 2200 | 4.48298e-05 | 0.000493128 |
| nDCG@K | 1 | semantic | structure | 1299 | 1.71863e-07 | 2.57795e-06 |
| nDCG@K | 1 | semantic | logical_unit | 2106.5 | 2.12334e-06 | 2.54801e-05 |
| nDCG@K | 1 | semantic | logical_unit_v2 | 1854 | 2.6617e-07 | 3.72638e-06 |
| nDCG@K | 3 | fixed_size | semantic | 1682 | 1.6128e-13 | 1.77408e-12 |
| nDCG@K | 3 | recursive | semantic | 1481.5 | 1.42613e-14 | 1.99658e-13 |
| nDCG@K | 3 | semantic | structure | 967.5 | 1.38894e-16 | 2.08341e-15 |
| nDCG@K | 3 | semantic | logical_unit | 1692 | 8.35262e-14 | 1.00231e-12 |
| nDCG@K | 3 | semantic | logical_unit_v2 | 1489 | 2.5349e-14 | 3.29537e-13 |
| nDCG@K | 5 | fixed_size | semantic | 1657 | 1.05672e-14 | 1.16239e-13 |
| nDCG@K | 5 | recursive | semantic | 1275 | 6.12435e-17 | 8.57408e-16 |
| nDCG@K | 5 | semantic | structure | 999 | 1.59411e-17 | 2.39116e-16 |
| nDCG@K | 5 | semantic | logical_unit | 1421.5 | 3.24378e-16 | 3.89253e-15 |
| nDCG@K | 5 | semantic | logical_unit_v2 | 1399.5 | 2.88182e-16 | 3.74637e-15 |
| nDCG@K | 10 | fixed_size | semantic | 1585.5 | 7.27061e-16 | 7.99767e-15 |
| nDCG@K | 10 | recursive | semantic | 1467.5 | 3.65972e-16 | 4.75764e-15 |
| nDCG@K | 10 | semantic | structure | 1028.5 | 5.22798e-18 | 7.84197e-17 |
| nDCG@K | 10 | semantic | logical_unit | 1542.5 | 4.52532e-16 | 5.43039e-15 |
| nDCG@K | 10 | semantic | logical_unit_v2 | 1456.5 | 2.1776e-16 | 3.04864e-15 |
| GNCDCG@K | 1 | fixed_size | semantic | 1873 | 1.31564e-06 | 1.71033e-05 |
| GNCDCG@K | 1 | recursive | semantic | 2201 | 4.5198e-05 | 0.000497178 |
| GNCDCG@K | 1 | semantic | structure | 1301 | 1.75546e-07 | 2.63319e-06 |
| GNCDCG@K | 1 | semantic | logical_unit | 2108.5 | 2.1627e-06 | 2.59523e-05 |
| GNCDCG@K | 1 | semantic | logical_unit_v2 | 1855 | 2.68829e-07 | 3.7636e-06 |
| GNCDCG@K | 3 | fixed_size | semantic | 1452 | 9.5211e-15 | 1.33295e-13 |
| GNCDCG@K | 3 | recursive | semantic | 1475.5 | 1.31525e-14 | 1.70982e-13 |
| GNCDCG@K | 3 | semantic | structure | 961.5 | 1.27262e-16 | 1.90893e-15 |
| GNCDCG@K | 3 | semantic | logical_unit | 1690 | 8.13707e-14 | 8.95078e-13 |
| GNCDCG@K | 3 | semantic | logical_unit_v2 | 1479 | 2.21698e-14 | 2.66037e-13 |
| GNCDCG@K | 5 | fixed_size | semantic | 1382.5 | 2.84757e-16 | 3.70184e-15 |
| GNCDCG@K | 5 | recursive | semantic | 1272 | 5.86324e-17 | 8.20854e-16 |
| GNCDCG@K | 5 | semantic | structure | 993 | 1.45792e-17 | 2.18687e-16 |
| GNCDCG@K | 5 | semantic | logical_unit | 1416.5 | 3.0217e-16 | 3.70184e-15 |
| GNCDCG@K | 5 | semantic | logical_unit_v2 | 1401.5 | 2.96486e-16 | 3.70184e-15 |
| GNCDCG@K | 10 | fixed_size | semantic | 1420 | 8.01196e-17 | 1.12168e-15 |
| GNCDCG@K | 10 | recursive | semantic | 1462.5 | 3.40997e-16 | 4.09197e-15 |
| GNCDCG@K | 10 | semantic | structure | 1023.5 | 4.84928e-18 | 7.27392e-17 |
| GNCDCG@K | 10 | semantic | logical_unit | 1546.5 | 4.78722e-16 | 5.26594e-15 |
| GNCDCG@K | 10 | semantic | logical_unit_v2 | 1455.5 | 2.14683e-16 | 2.79088e-15 |

## Interpretation limits

- These are paired results for the observed 160-question set.
- The tests do not establish universal strategy superiority.
- Kendall's W interpretation bands are heuristic.
- Wilcoxon results can be affected by ties and many zero differences.
