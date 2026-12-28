# 稳定性统计检验报告

## 方法说明

- **Kruskal-Wallis H检验**: 非参数多组比较，检验三策略是否有显著差异

- **Mann-Whitney U检验**: 两两比较（双侧），带Bonferroni校正

- **Levene检验**: 方差齐性检验（直接比较稳定性/散布）

- **Fligner-Killeen检验**: 非参数方差齐性检验

---


## euclidean_ackley

| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|--------|-----------|-------------------|--------------------|

| Mean ± Std | 0.0464 ± 0.0591 | | |




**Kruskal-Wallis H-test**: H=18.4646, p=0.000098 (**显著差异**)

**Levene方差齐性检验**: W=14.3124, p=0.000009 (**方差不齐**（稳定性有显著差异）)

**Fligner-Killeen检验**: χ²=9.4461, p=0.008888


### 两两比较 (Mann-Whitney U, 双侧)

| Pair | U-stat | p-value | Bonferroni-corrected | Significant |

|------|--------|---------|---------------------|-------------|

| Vanilla GA vs Euclidean Kriging | 66.0 | 0.000305 | 0.000914 | ✅ |

| Vanilla GA vs riemannian_kriging | 61.0 | 0.000179 | 0.000538 | ✅ |

| Euclidean Kriging vs riemannian_kriging | 223.0 | 0.542772 | 1.000000 | ❌ |


### Effect Size (Cliff's Delta)

| Pair | Cliff's δ | Interpretation |

|------|-----------|----------------|

| Vanilla GA vs Euclidean Kriging | -0.6700 | large |

| Vanilla GA vs riemannian_kriging | -0.6950 | large |

| Euclidean Kriging vs riemannian_kriging | 0.1150 | negligible |


### 稳定性对比 (方差比)

| 策略对 | 方差比 | 谁更稳定 |

|--------|--------|----------|

| Riemannian vs Euclidean | 1.0975 | Euclidean Kriging |

| Riemannian vs Vanilla | 592.7633 | Vanilla GA |


## euclidean_rastrigin

| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|--------|-----------|-------------------|--------------------|

| Mean ± Std | 0.9659 ± 1.2452 | | |




**Kruskal-Wallis H-test**: H=32.9452, p=0.000000 (**显著差异**)

**Levene方差齐性检验**: W=8.9563, p=0.000415 (**方差不齐**（稳定性有显著差异）)

**Fligner-Killeen检验**: χ²=16.7072, p=0.000236


### 两两比较 (Mann-Whitney U, 双侧)

| Pair | U-stat | p-value | Bonferroni-corrected | Significant |

|------|--------|---------|---------------------|-------------|

| Vanilla GA vs Euclidean Kriging | 12.0 | 0.000000 | 0.000001 | ✅ |

| Vanilla GA vs riemannian_kriging | 22.0 | 0.000002 | 0.000005 | ✅ |

| Euclidean Kriging vs riemannian_kriging | 191.0 | 0.818149 | 1.000000 | ❌ |


### Effect Size (Cliff's Delta)

| Pair | Cliff's δ | Interpretation |

|------|-----------|----------------|

| Vanilla GA vs Euclidean Kriging | -0.9400 | large |

| Vanilla GA vs riemannian_kriging | -0.8900 | large |

| Euclidean Kriging vs riemannian_kriging | -0.0450 | negligible |


### 稳定性对比 (方差比)

| 策略对 | 方差比 | 谁更稳定 |

|--------|--------|----------|

| Riemannian vs Euclidean | 1.4600 | Euclidean Kriging |

| Riemannian vs Vanilla | 15.9483 | Vanilla GA |


## sphere_ackley

| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|--------|-----------|-------------------|--------------------|

| Mean ± Std | 1.5738 ± 1.4170 | | |




**Kruskal-Wallis H-test**: H=4.7725, p=0.091976 (无显著差异)

**Levene方差齐性检验**: W=3.7628, p=0.029179 (**方差不齐**（稳定性有显著差异）)

**Fligner-Killeen检验**: χ²=6.3778, p=0.041217


### 两两比较 (Mann-Whitney U, 双侧)

| Pair | U-stat | p-value | Bonferroni-corrected | Significant |

|------|--------|---------|---------------------|-------------|

| Vanilla GA vs Euclidean Kriging | 130.0 | 0.060111 | 0.180332 | ❌ |

| Vanilla GA vs riemannian_kriging | 136.0 | 0.085855 | 0.257565 | ❌ |

| Euclidean Kriging vs riemannian_kriging | 230.0 | 0.424883 | 1.000000 | ❌ |


### Effect Size (Cliff's Delta)

| Pair | Cliff's δ | Interpretation |

|------|-----------|----------------|

| Vanilla GA vs Euclidean Kriging | -0.3500 | medium |

| Vanilla GA vs riemannian_kriging | -0.3200 | small |

| Euclidean Kriging vs riemannian_kriging | 0.1500 | small |


### 稳定性对比 (方差比)

| 策略对 | 方差比 | 谁更稳定 |

|--------|--------|----------|

| Riemannian vs Euclidean | 0.6454 | Riemannian Kriging |

| Riemannian vs Vanilla | 0.5462 | Riemannian GA |


## sphere_geodesic_target

| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|--------|-----------|-------------------|--------------------|

| Mean ± Std | 0.0000 ± 0.0000 | | |




**Kruskal-Wallis H-test**: H=3.7351, p=0.154505 (无显著差异)

**Levene方差齐性检验**: W=1.7742, p=0.178853 (方差齐性（稳定性无显著差异）)

**Fligner-Killeen检验**: χ²=3.8698, p=0.144441


### 两两比较 (Mann-Whitney U, 双侧)

| Pair | U-stat | p-value | Bonferroni-corrected | Significant |

|------|--------|---------|---------------------|-------------|

| Vanilla GA vs Euclidean Kriging | 230.0 | 0.080631 | 0.241893 | ❌ |

| Vanilla GA vs riemannian_kriging | 210.0 | 0.342112 | 1.000000 | ❌ |

| Euclidean Kriging vs riemannian_kriging | 179.5 | 0.298790 | 0.896371 | ❌ |


### Effect Size (Cliff's Delta)

| Pair | Cliff's δ | Interpretation |

|------|-----------|----------------|

| Vanilla GA vs Euclidean Kriging | 0.1500 | small |

| Vanilla GA vs riemannian_kriging | 0.0500 | negligible |

| Euclidean Kriging vs riemannian_kriging | -0.1025 | negligible |


### 稳定性对比 (方差比)

| 策略对 | 方差比 | 谁更稳定 |

|--------|--------|----------|

| Riemannian vs Euclidean | 0.0015 | Riemannian Kriging |

| Riemannian vs Vanilla | 25615.9849 | Vanilla GA |


## sphere_rastrigin

| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|--------|-----------|-------------------|--------------------|

| Mean ± Std | 2.7213 ± 1.7165 | | |




**Kruskal-Wallis H-test**: H=4.2239, p=0.121000 (无显著差异)

**Levene方差齐性检验**: W=2.1598, p=0.124696 (方差齐性（稳定性无显著差异）)

**Fligner-Killeen检验**: χ²=4.8146, p=0.090059


### 两两比较 (Mann-Whitney U, 双侧)

| Pair | U-stat | p-value | Bonferroni-corrected | Significant |

|------|--------|---------|---------------------|-------------|

| Vanilla GA vs Euclidean Kriging | 124.0 | 0.041124 | 0.123371 | ❌ |

| Vanilla GA vs riemannian_kriging | 162.0 | 0.310402 | 0.931207 | ❌ |

| Euclidean Kriging vs riemannian_kriging | 237.0 | 0.323482 | 0.970445 | ❌ |


### Effect Size (Cliff's Delta)

| Pair | Cliff's δ | Interpretation |

|------|-----------|----------------|

| Vanilla GA vs Euclidean Kriging | -0.3800 | medium |

| Vanilla GA vs riemannian_kriging | -0.1900 | small |

| Euclidean Kriging vs riemannian_kriging | 0.1850 | small |


### 稳定性对比 (方差比)

| 策略对 | 方差比 | 谁更稳定 |

|--------|--------|----------|

| Riemannian vs Euclidean | 0.9555 | Riemannian Kriging |

| Riemannian vs Vanilla | 2.4492 | Vanilla GA |


## sphere_vmf_mixture

| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|--------|-----------|-------------------|--------------------|

| Mean ± Std | -6.0215 ± 1.8544 | | |




**Kruskal-Wallis H-test**: H=32.6724, p=0.000000 (**显著差异**)

**Levene方差齐性检验**: W=0.2915, p=0.748266 (方差齐性（稳定性无显著差异）)

**Fligner-Killeen检验**: χ²=3.4371, p=0.179327


### 两两比较 (Mann-Whitney U, 双侧)

| Pair | U-stat | p-value | Bonferroni-corrected | Significant |

|------|--------|---------|---------------------|-------------|

| Vanilla GA vs Euclidean Kriging | 224.0 | 0.438091 | 1.000000 | ❌ |

| Vanilla GA vs riemannian_kriging | 30.0 | 0.000003 | 0.000008 | ✅ |

| Euclidean Kriging vs riemannian_kriging | 25.0 | 0.000002 | 0.000005 | ✅ |


### Effect Size (Cliff's Delta)

| Pair | Cliff's δ | Interpretation |

|------|-----------|----------------|

| Vanilla GA vs Euclidean Kriging | 0.1200 | negligible |

| Vanilla GA vs riemannian_kriging | -0.8500 | large |

| Euclidean Kriging vs riemannian_kriging | -0.8750 | large |


### 稳定性对比 (方差比)

| 策略对 | 方差比 | 谁更稳定 |

|--------|--------|----------|

| Riemannian vs Euclidean | 0.9991 | Riemannian Kriging |

| Riemannian vs Vanilla | 0.8920 | Riemannian GA |
