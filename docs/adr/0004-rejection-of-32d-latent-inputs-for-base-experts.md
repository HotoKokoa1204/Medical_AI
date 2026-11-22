# ADR-0004: Rejection of 32-Dimensional Latent Inputs for Base Clinical Experts

> **Status**: Accepted (Rejecting 32d latent inputs for experts; mandating 143d raw tabular features for base experts)  
> **Date**: 2026-11-09  
> **Author**: KafuuChino & MedicalAI Research Team  
> **Deciders**: AGILAB MedicalAI Core  
> **Context**: Base Expert Input Representation & MoE Feature Decoupling  
> **Related ADRs**: [ADR-0003: Tabular VAE Representation & 11-Expert Dynamic Gating Network Architecture](./0003-tabular-vae-and-mixture-of-experts-gating-architecture.md)  
> **Tracked Issue**: [GitHub Issue #11](https://github.com/HotoKokoa1204/Medical_AI/issues/11)  

---

## 1. Context

Following the architecture established in ADR-0003—where a 32-dimensional Tabular VAE latent space ($Z \in \mathbb{R}^{32}$) conditions a deep dynamic gating network across 11 base clinical experts—an alternative formulation was hypothesized and tested:

*Hypothesis*: Can all 11 base clinical experts (Logistic Regression, KNN, GaussianNB, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, XGBoost, CatBoost, SVM) be trained directly on the smooth 32-dimensional latent representations ($Z$) instead of the raw 143-dimensional tabular feature space ($X \in \mathbb{R}^{143}$), thereby streamlining feature representation and eliminating tabular sparsity across the entire pipeline?

To answer this question conclusively, a rigorous controlled experiment was conducted (`scripts/experiment_32d_experts.py`):
1. The frozen `TabularVAE` encoder projected both the 4,029 training cohort and 1,112 uncurated test cohort records into $Z \in \mathbb{R}^{32}$.
2. All 11 baseline algorithms were trained across the identical 5 static folds on pure clinical distribution (native class weights, no SMOTE).
3. The MoE Gating Network was retrained on $[Z \parallel P^{32d}]$ via 5-fold OOF predictions and evaluated on the untouched 1,112 test cohort.

---

## 2. Empirical Findings

The experimental results demonstrated widespread degradation across key clinical decision metrics, particularly in the tree-based ensemble models that dominate tabular clinical prognosis:

| Model Paradigm | ROC-AUC (143d) | ROC-AUC (32d) | Δ AUC | PR-AUC (143d) | PR-AUC (32d) | Δ PR-AUC | Optimal F1 (143d) | Optimal F1 (32d) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9271 | 0.9063 | -0.0208 | 0.7551 | 0.6844 | **-0.0707** | 0.6698 | 0.6377 |
| **XGBoost** | 0.9152 | 0.8984 | -0.0168 | 0.7380 | 0.6905 | **-0.0475** | 0.6879 | 0.6362 |
| **CatBoost** | 0.9285 | 0.9196 | -0.0089 | 0.7668 | 0.7408 | -0.0260 | 0.6719 | 0.6592 |
| **Decision Tree** | 0.8361 | 0.7559 | **-0.0802** | 0.5102 | 0.5157 | +0.0054 | 0.5915 | 0.5378 |
| **MoE (Ensemble)** | 0.9104 | 0.9036 | -0.0068 | 0.7063 | 0.7122 | +0.0059 | 0.6620 | **0.6169** |

### Failure Mechanism
1. **Destruction of Axis-Aligned Orthogonal Splits**:
   Decision trees rely fundamentally on axis-aligned orthogonal splits along concrete clinical measurements (e.g., serum albumin $< 3.5\text{ g/dL}$, Kt/V $< 1.2$, or specific comorbidity flags). Compressing these 143 distinct variables into 32 continuous latent representations entangles physiological markers, destroying the sharp localized decision boundaries required by tree ensembles.
2. **Degradation of Base Expert Diversity**:
   Because all 11 algorithms were forced onto the identical smooth latent manifold, the error diversity among base experts collapsed. This directly reduced the ensemble advantage of the MoE Gating Network, causing the overall MoE F1 score to drop from 0.6620 to 0.6169.
3. **Limited Upside in Linear/Parametric Models**:
   While Logistic Regression (ROC-AUC 0.9165 $\to$ 0.9203) and GaussianNB (0.7116 $\to$ 0.8508) benefited from the Gaussian-like latent regularization, their marginal gains did not compensate for the significant performance collapse of the leading tree-based models.

---

## 3. Decision

1. **Permanently reject feeding 32-dimensional VAE latent representations ($Z$) into base clinical experts**.
2. **Strictly mandate the dual-track architecture defined in ADR-0003**:
   - **Base Experts ($E_1, \dots, E_{11}$)**: Must ingest exclusively the **143-dimensional raw tabular features** ($X \in \mathbb{R}^{143}$), ensuring full granular clinical resolution for non-linear decision trees and boosting algorithms.
   - **Gating Network ($G$)**: Must ingest exclusively the **concatenated 43-dimensional representation** ($[Z \in \mathbb{R}^{32} \parallel P \in \mathbb{R}^{11}]$), utilizing $Z$ strictly as a low-dimensional patient macro-phenotype descriptor for gate routing.

---

## 4. Consequences

### Positive:
- **Preserved Clinical Precision**: Base models retain direct access to uncompressed physiological thresholds and prescription flags.
- **Architectural Clarity**: Clear separation between *individual risk discrimination* (performed on raw features by base experts) and *meta-level confidence routing* (performed on latent space by the gating network).
- **Prevented Regressions**: Prevents future optimization passes from mistakenly replacing raw tabular inputs with latent embeddings.

### Negative / Trade-offs:
- **Two Separate Input Representations**: Training and inference must maintain both $X \in \mathbb{R}^{143}$ (for base experts) and $Z = \mu_{\text{enc}}(X) \in \mathbb{R}^{32}$ (for the gate). However, runtime latency is dominated by base model inference (~1.5s) while VAE encoding is negligible (~5ms).

---

## 5. Artifacts and References
- Empirical Benchmark Comparison: [`reports/benchmark_metrics_32d.csv`](../reports/benchmark_metrics_32d.csv)
- Detailed Analysis Report: [`reports/experiment_32d_summary.md`](../reports/experiment_32d_summary.md)
- Standalone Experiment Script: [`scripts/experiment_32d_experts.py`](../scripts/experiment_32d_experts.py)
