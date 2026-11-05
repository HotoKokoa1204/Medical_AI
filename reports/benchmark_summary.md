# AGILAB MedicalAI: 11-Algorithm Benchmark Suite Leaderboard

## Cohort & Methodology Summary
- **Cohort**: Longitudinal Hemodialysis Rolling 3-Year Dynamic Cohort
- **Training Records**: 4,029 observations (purified via $T^2$ & SPE)
- **Uncurated Test Records**: 1,112 observations (100% unpruned)
- **Validation Scheme**: 5-Fold Stratified Group Partition (`PatientID`)
- **Resampling**: In-Fold `SMOTE-NC` (mode for discrete flags)
- **Threshold Calibration**: Optimal cutoff $T^* \in [0.05, 0.95]$ on OOF
- **Blinding Principle**: Test labels isolated and untouched

## Performance Leaderboard (Ranked by ROC-AUC)

| Model | Optimal $T^*$ | ROC-AUC | PR-AUC | Brier | Acc ($T=0.5$) | Sens ($T=0.5$) | Spec ($T=0.5$) | F1 ($T=0.5$) | Kappa ($T=0.5$) | Acc ($T^*$) | Sens ($T^*$) | Spec ($T^*$) | F1 ($T^*$) | Kappa ($T^*$) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **CatBoost** | `0.53` | 0.9285 | 0.7668 | 0.0816 | 0.8858 | 0.6904 | 0.9279 | 0.6817 | 0.6121 | 0.8867 | 0.6548 | 0.9366 | 0.6719 | 0.6035 |
| **Random Forest** | `0.45` | 0.9271 | 0.7551 | 0.0977 | 0.8849 | 0.6447 | 0.9366 | 0.6649 | 0.5955 | 0.8741 | 0.7208 | 0.9071 | 0.6698 | 0.5925 |
| **SVM** | `0.31` | 0.9251 | 0.7446 | 0.0794 | 0.8849 | 0.5533 | 0.9563 | 0.6301 | 0.5634 | 0.8822 | 0.7005 | 0.9213 | 0.6781 | 0.6061 |
| **Logistic Regression** | `0.75` | 0.9165 | 0.7545 | 0.1046 | 0.8561 | 0.8020 | 0.8678 | 0.6639 | 0.5758 | 0.8759 | 0.5736 | 0.9410 | 0.6209 | 0.5473 |
| **XGBoost** | `0.42` | 0.9152 | 0.7380 | 0.0872 | 0.8795 | 0.6802 | 0.9224 | 0.6667 | 0.5932 | 0.8768 | 0.7665 | 0.9005 | 0.6879 | 0.6122 |
| **AdaBoost** | `0.47` | 0.9113 | 0.6967 | 0.1729 | 0.8714 | 0.5127 | 0.9486 | 0.5855 | 0.5112 | 0.8615 | 0.6548 | 0.9060 | 0.6262 | 0.5414 |
| **Gradient Boosting** | `0.23` | 0.9106 | 0.7268 | 0.0859 | 0.8741 | 0.4822 | 0.9585 | 0.5758 | 0.5051 | 0.8750 | 0.7208 | 0.9082 | 0.6714 | 0.5947 |
| **MoE (Tabular VAE Gated)** | `0.29` | 0.9104 | 0.7063 | 0.0878 | 0.8804 | 0.5888 | 0.9432 | 0.6356 | 0.5646 | 0.8687 | 0.7259 | 0.8995 | 0.6620 | 0.5813 |
| **Extra Trees** | `0.56` | 0.9085 | 0.6999 | 0.1214 | 0.8651 | 0.7005 | 0.9005 | 0.6479 | 0.5650 | 0.8768 | 0.6345 | 0.9290 | 0.6460 | 0.5714 |
| **Decision Tree** | `0.57` | 0.8361 | 0.5102 | 0.1474 | 0.7995 | 0.7563 | 0.8087 | 0.5720 | 0.4510 | 0.8174 | 0.7462 | 0.8328 | 0.5915 | 0.4804 |
| **KNN** | `0.15` | 0.8335 | 0.5718 | 0.1022 | 0.8660 | 0.3553 | 0.9760 | 0.4844 | 0.4189 | 0.8255 | 0.6447 | 0.8645 | 0.5670 | 0.4597 |
| **GaussianNB** | `0.93` | 0.7116 | 0.2820 | 0.6339 | 0.3660 | 0.9442 | 0.2415 | 0.3454 | 0.0787 | 0.3669 | 0.9442 | 0.2426 | 0.3457 | 0.0792 |

## Anti-Leakage Audit Trail
- [x] Uncurated test set count strictly 1,112 (zero synthetic instances).
- [x] Patient isolation: Train $\cap$ Test patient IDs = $\emptyset$.
- [x] In-fold SMOTE-NC: Resampling strictly inside CV training folds.
- [x] Out-of-fold threshold: $T^*$ selected purely on OOF probabilities.
- [x] Static fold consumption: 5-fold partition with zero leakage.

> **Note**: 詳細的 Tabular VAE Mixture-of-Experts (MoE) 架構細節、門控路由分佈（年齡與共病亞群權重分配）、以及高解析度 ROC/PR 曲線，請參閱專屬報告 [`reports/moe_summary.md`](moe_summary.md) 與指標表 [`reports/moe_metrics.csv`](moe_metrics.csv)。
