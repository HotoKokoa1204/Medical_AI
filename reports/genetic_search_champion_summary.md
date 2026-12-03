# AGILAB MedicalAI: Genetic Architecture Search Champion Summary

## Executive Summary & Champion Architecture

- **Optimal Decision Threshold**: $T^* = 0.45$ (calibrated on OOF)
- **OOF F1-Score at $T^*$**: 0.6426
- **Active Experts Count**: 7 / 11
- **Active Expert Algorithms**: logistic_regression, knn, gaussiannb, random_forest, gradient_boosting, catboost, svm
- **Binary Expert Mask**: `11101001011`
- **VAE Latent Dimensionality ($d_z$)**: 4
- **Gating Hidden Dimensionality ($d_h$)**: 8
- **Dropout Rate**: 0.0650
- **Learning Rate**: 0.001104
- **Weight Decay**: 0.000010
- **OOF Fitness**: PR-AUC = 0.7068, Brier = 0.0953

## Untouched Test Cohort Generalization Performance (N=1,112)

| Metric | Default Cutoff ($T=0.50$) | Calibrated Optimal ($T^*=0.45$) | Delta (%) |
|:---|:---:|:---:|:---:|
| **ROC-AUC** | 0.9300 | 0.9300 | - |
| **PR-AUC** | 0.7716 | 0.7716 | - |
| **Brier Score** | 0.0760 | 0.0760 | - |
| **Accuracy** | 0.8912 | 0.8912 | +0.00% |
| **Sensitivity** | 0.5838 | 0.6396 | +5.58% |
| **Specificity** | 0.9574 | 0.9454 | -1.20% |
| **F1-Score** | 0.6553 | 0.6756 | +2.03% |
| **Cohen's Kappa** | 0.5918 | 0.6105 | +1.87% |

## Dynamic Expert Routing Weight Allocation

| Candidate Expert | Active | Average Routing Weight | Allocation % |
|:---|:---:|:---:|:---:|
| **gradient_boosting** | Yes | 0.3707 | 37.07% |
| **svm** | Yes | 0.3271 | 32.71% |
| **catboost** | Yes | 0.1256 | 12.56% |
| **knn** | Yes | 0.0815 | 8.15% |
| **logistic_regression** | Yes | 0.0699 | 6.99% |
| **gaussiannb** | Yes | 0.0227 | 2.27% |
| **random_forest** | Yes | 0.0025 | 0.25% |
| **decision_tree** | No (Pruned) | 0.0000 | 0.00% |
| **extra_trees** | No (Pruned) | 0.0000 | 0.00% |
| **adaboost** | No (Pruned) | 0.0000 | 0.00% |
| **xgboost** | No (Pruned) | 0.0000 | 0.00% |

## Quality Gate & Anti-Leakage Audit

- [x] **Invariant 2**: Softmax partition of unity (weights sum to 1.0).
- [x] **Invariant 3**: Convex combination probability bounds.
- [x] **Invariant 4**: Stratified Group 5-Fold patient isolation.
- [x] **Invariant 6**: Test cohort (N=1,112) non-contaminated.
- [x] **ADR-0005**: PR-AUC dominant selection with Brier tie-breaker.
