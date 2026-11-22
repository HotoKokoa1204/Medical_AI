# ADR-0005: Multi-Objective Genetic Architecture Search (NSGA-II) for Dynamic Mixture of Experts

> **Status**: Accepted  
> **Date**: 2026-11-22  
> **Author**: KafuuChino & MedicalAI Research Team  
> **Deciders**: AGILAB MedicalAI Core  
> **Context**: Dynamic Routing Optimization & Combinatorial Expert Selection  
> **Related ADRs**: 
> - [ADR-0003: Tabular VAE Representation & 11-Expert Dynamic Gating Network Architecture](./0003-tabular-vae-and-mixture-of-experts-gating-architecture.md)
> - [ADR-0004: Rejection of 32-Dimensional Latent Inputs for Base Clinical Experts](./0004-rejection-of-32d-latent-inputs-for-base-experts.md)
> **Tracked Issue**: [GitHub Issue #11](https://github.com/HotoKokoa1204/Medical_AI/issues/11)  

---

## 1. Context

Following ADR-0003 and ADR-0004, the baseline Mixture of Experts (MoE) system routed between all 11 candidate algorithms using a 32-dimensional Tabular VAE latent space ($Z \in \mathbb{R}^{32}$) and a 64-unit MLP gating network. Empirical ablations revealed three critical structural bottlenecks:

1. **Sandwich Squeeze & Expert Redundancy**:
   Feeding all 11 algorithms simultaneously created severe gradient competition. Models with high pairwise correlation and slight calibration biases (e.g., Random Forest vs. Gradient Boosting) suffered from destructive interference, where Random Forest was marginalized ($w \approx 0.03\%$).
2. **Spurious Alarm Bells in Over-parameterized Gates**:
   A wide hidden layer ($d_h=64$) enabled the gating network to overfit to extreme outliers, allocating weight ($>5\%$) to poorly calibrated models (such as GaussianNB outputting saturated $1.0$ predictions on positive deaths) as an emergency BCE loss reducer.
3. **Information Bottleneck Breakdown**:
   When the VAE latent space was compressed to $d_z = 4$ and gating hidden layer to $d_h = 4$, PR-AUC surged from 0.7250 to 0.7653, and GaussianNB weight dropped from 5.08% to 0.06%. However, manually grid-searching the combinatorial explosion of $2^{11} = 2,048$ possible expert subsets alongside continuous neural hyperparameters ($d_z, d_h, \text{lr}, \text{dropout}, \text{weight\_decay}$) is intractable.

---

## 2. Decision

We adopt a **Multi-Objective Genetic Architecture Search (NSGA-II)** framework to jointly discover the optimal discrete subset of Candidate Experts and continuous Gating Network hyperparameters.

### 2.1 Joint Chromosome Representation
Each individual chromosome $\mathbf{c}$ encodes:
- **Binary Expert Mask**: $\mathbf{m} \in \{0, 1\}^{11}$ indexing active algorithms among the 11 baseline classifiers.
- **VAE Latent Dimensionality**: $d_z \in [2, 32]$ (integer).
- **Gating Hidden Dimensionality**: $d_h \in [2, 32]$ (integer).
- **Dropout Rate**: $p_{\text{drop}} \in [0.0, 0.3]$ (continuous).
- **Learning Rate**: $\eta \in [10^{-4}, 10^{-2}]$ (continuous, log-scaled).
- **Weight Decay**: $\lambda \in [10^{-5}, 10^{-2}]$ (continuous, log-scaled).

### 2.2 Unconstrained Evolutionary Selection & Degeneracy Protection
- **No Artificial Sparsity Penalty**: Expert count is excluded from fitness penalties. Selection is dictated entirely by predictive capability; the evolutionary pressure naturally favours complementary multi-expert subsets over degenerate single models.
- **Zero-Expert Lethal Penalty**: If mutation yields $\sum m_i = 0$, the individual is assigned lethal fitness ($\text{PR-AUC} = 0.0, \text{Brier} = 1.0$) and culled naturally during tournament selection. Any combination with $\sum m_i \ge 1$ competes freely.

### 2.3 Dual-Objective Fitness & Anti-Leakage Protocol
- **Evaluation Sandbox**: Fitness is calculated exclusively on Stratified Group 5-Fold Out-of-Fold (OOF) cross-validation ($N=4,029$). The uncurated test cohort ($N=1,112$) remains strictly isolated until the single Champion chromosome is finalized.
- **Objectives**:
  1. Maximize OOF PR-AUC (Clinical discrimination under high-class imbalance).
  2. Minimize OOF Brier Score (Probabilistic calibration error).
- **Champion Decision Rule**: The Pareto front solution maximizing OOF PR-AUC is selected. In the event of marginal ties ($\Delta \text{PR-AUC} \le 0.002$), the candidate with the lowest Brier score is designated Champion.

### 2.4 Dynamic On-Demand Latent Cache
To prevent redundant VAE training across generations for identical latent dimensions $d_z$, an in-memory/disk feature store caches pre-trained VAEs and extracted latent tensors $\mathbf{Z}^{(d_z)}$. Duplicate evaluations for a previously trained $d_z$ execute in $0\text{ ms}$, reducing total search runtime by over 70%.

---

## 3. Consequences

### Positive
- **Automated Complementarity Discovery**: Replaces manual heuristic pruning with an empirical search across all $2^{11}$ expert combinations.
- **Robust Calibration**: Simultaneous optimization of PR-AUC and Brier score prevents overconfidence.
- **Computational Tractability**: On-demand latent caching enables full population evolution within 40–50 minutes on a single GPU.

### Negative / Trade-offs
- **Stochastic Optimization**: Genetic algorithms do not guarantee reaching the global optimum within finite generations.
- **Increased Pipeline Complexity**: Requires maintaining genetic search scripts and checkpointing infrastructure.
