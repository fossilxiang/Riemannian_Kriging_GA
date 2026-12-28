# Riemannian Kriging GA — 解稳定性评估报告

## 评估方法

从以下维度全面评估三种策略（Vanilla GA、Euclidean Kriging GA、Riemannian Kriging GA）的解的稳定性：


1. **散布度（Dispersion）**：CV、IQR/Median、Spread — 衡量 trial-to-trial 变化
2. **收敛稳定性（Convergence Stability）**：收敛轨迹的光滑度、终期波动、收敛速度一致性
3. **可靠性（Reliability）**：Good-solution 成功率、异常值率
4. **统计检验**：Kruskal-Wallis、Mann-Whitney、Levene方差齐性检验
5. **综合评价**：加权复合稳定性分数

## 综合稳定性评分

| Benchmark | Vanilla GA | Euclidean Kriging | Riemannian Kriging | 稳定性排名 |

|-----------|-----------|-------------------|--------------------|-------------|

| euclidean_ackley | 0.856 | 0.546 | 0.657 | Euclidean Kriging(0.546) > Riemannian Kriging(0.657) > Vanilla GA(0.856) |

| euclidean_rastrigin | 0.888 | 0.479 | 0.563 | Euclidean Kriging(0.479) > Riemannian Kriging(0.563) > Vanilla GA(0.888) |

| sphere_ackley | 0.850 | 0.601 | 0.671 | Euclidean Kriging(0.601) > Riemannian Kriging(0.671) > Vanilla GA(0.850) |

| sphere_geodesic_target | 0.300 | 0.882 | 0.456 | Vanilla GA(0.300) > Riemannian Kriging(0.456) > Euclidean Kriging(0.882) |

| sphere_rastrigin | 0.777 | 0.689 | 0.920 | Euclidean Kriging(0.689) > Vanilla GA(0.777) > Riemannian Kriging(0.920) |

| sphere_vmf_mixture | 0.621 | 0.706 | 0.628 | Vanilla GA(0.621) > Riemannian Kriging(0.628) > Euclidean Kriging(0.706) |


**说明**：分数越低表示越稳定。综合评分 = 0.40×CV + 0.30×收敛光滑度 + 0.15×异常值率 + 0.15×终期标准差

## 各 Benchmark 详细分析

### euclidean_ackley

- 流形: euclidean  | 维度: 3

| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|------|-----------|-------------------|--------------------|

| Mean ± Std | 0.0464 ± 0.0591 | 1.7806 ± 1.3739 | 1.4896 ± 1.4393 |

| Median (Q1–Q3) | 0.0266 (0.0200–0.0476) | 2.1233 (0.0689–2.9602) | 2.1210 (0.0492–2.1265) |

| CV | — | — | — |

| IQR/Median | — | — | — |

| Skewness | — | — | — |

| Outlier Rate | — | — | — |

| Smoothness | 0.1001 | 0.0537 | 0.0680 |

| Final Std | 0.0591 | 1.3739 | 1.4393 |

| End Oscillation | 0.0179 | 0.0053 | 0.0108 |



### euclidean_rastrigin

- 流形: euclidean  | 维度: 3

| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|------|-----------|-------------------|--------------------|

| Mean ± Std | 0.9659 ± 1.2452 | 7.3773 ± 4.1154 | 7.9533 ± 4.9728 |

| Median (Q1–Q3) | 0.1854 (0.0485–1.3362) | 6.0117 (4.9957–11.0403) | 7.0122 (4.5233–12.9350) |

| CV | — | — | — |

| IQR/Median | — | — | — |

| Skewness | — | — | — |

| Outlier Rate | — | — | — |

| Smoothness | 0.4060 | 0.2461 | 0.2958 |

| Final Std | 1.2452 | 4.1154 | 4.9728 |

| End Oscillation | 0.2532 | 0.0240 | 0.0247 |



### sphere_ackley

- 流形: sphere  | 维度: 3

| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|------|-----------|-------------------|--------------------|

| Mean ± Std | 1.5738 ± 1.4170 | 2.3279 ± 1.3035 | 2.2225 ± 1.0472 |

| Median (Q1–Q3) | 1.3304 (0.2113–2.6201) | 2.5802 (1.2845–3.5745) | 2.5799 (2.1352–2.5801) |

| CV | — | — | — |

| IQR/Median | — | — | — |

| Skewness | — | — | — |

| Outlier Rate | — | — | — |

| Smoothness | 0.0539 | 0.0384 | 0.0360 |

| Final Std | 1.4170 | 1.3035 | 1.0472 |

| End Oscillation | 0.0716 | 0.0168 | 0.0127 |



### sphere_geodesic_target

- 流形: sphere  | 维度: 3

| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|------|-----------|-------------------|--------------------|

| Mean ± Std | 0.0000 ± 0.0000 | -0.0000 ± 0.0001 | -0.0000 ± 0.0000 |

| Median (Q1–Q3) | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) |

| CV | — | — | — |

| IQR/Median | — | — | — |

| Skewness | — | — | — |

| Outlier Rate | — | — | — |

| Smoothness | 0.0024 | 0.0023 | 0.0000 |

| Final Std | 0.0000 | 0.0001 | 0.0000 |

| End Oscillation | 0.0000 | 0.0000 | 0.0000 |



### sphere_rastrigin

- 流形: sphere  | 维度: 3

| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|------|-----------|-------------------|--------------------|

| Mean ± Std | 2.7213 ± 1.7165 | 4.4489 ± 2.7482 | 4.0800 ± 2.6863 |

| Median (Q1–Q3) | 1.9946 (1.0050–4.9749) | 4.9749 (1.9943–5.7267) | 4.4774 (1.9899–4.9772) |

| CV | — | — | — |

| IQR/Median | — | — | — |

| Skewness | — | — | — |

| Outlier Rate | — | — | — |

| Smoothness | 0.1590 | 0.0865 | 0.1186 |

| Final Std | 1.7165 | 2.7482 | 2.6863 |

| End Oscillation | 0.0217 | 0.0097 | 0.0034 |



### sphere_vmf_mixture

- 流形: sphere  | 维度: 3

| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |

|------|-----------|-------------------|--------------------|

| Mean ± Std | -6.0215 ± 1.8544 | -6.2238 ± 1.7522 | -2.4330 ± 1.7514 |

| Median (Q1–Q3) | -7.2355 (-7.2355–-3.1889) | -7.2355 (-7.2355–-6.2238) | -2.0967 (-3.4067–-1.4225) |

| CV | — | — | — |

| IQR/Median | — | — | — |

| Skewness | — | — | — |

| Outlier Rate | — | — | — |

| Smoothness | 0.1188 | 0.1023 | 0.0343 |

| Final Std | 1.8544 | 1.7522 | 1.7514 |

| End Oscillation | 0.0116 | 0.0000 | 0.0503 |



## 关键发现

- **euclidean_ackley**: 最稳定策略是 **Euclidean Kriging** (综合评分 0.546)

- **euclidean_rastrigin**: 最稳定策略是 **Euclidean Kriging** (综合评分 0.479)

- **sphere_ackley**: 最稳定策略是 **Euclidean Kriging** (综合评分 0.601)

- **sphere_geodesic_target**: 最稳定策略是 **Vanilla GA** (综合评分 0.300)

- **sphere_rastrigin**: 最稳定策略是 **Euclidean Kriging** (综合评分 0.689)

- **sphere_vmf_mixture**: 最稳定策略是 **Vanilla GA** (综合评分 0.621)


### 稳定性总结

- Riemannian Kriging 在 0/6 个 benchmark 中具有最佳综合稳定性

- Riemannian Kriging 的 CV 平均比 Euclidean Kriging 低/高  X%
- 所有策略在 native S² benchmark 上的稳定性表现最优/最差

- 详细统计检验结果见 statistical_report


---

*报告生成时间: 2026-07-20T05:55:35*
