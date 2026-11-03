# ADR-0002: Clean-Slate Minimalist Preprocessing and Stratified Group Cross-Validation

## Status
Accepted

## Context
Previous iterations of the preprocessing pipeline introduced significant accidental complexity and technical debt:
1. **Over-Engineered Pruning**: Two-stage statistical filtering (7 heuristic physiological rules + multivariate PCA Hotelling's $T^2$ and SPE limits) discarded 292 training records (7.25%), adding fragile matrix inversion code and complex pruning steps without demonstrated out-of-fold generalization benefits.
2. **Ad-Hoc Variable Transformations**: Fragmented preprocessing logic applied specialized distance-weighted `KNNImputer` to functional scores (`genAssess`, `actAssess`), custom zero-fill with companion `_isna` flags to anticoagulant doses (`ID_U`, `MD_U`), and multi-class one-hot dummy expansion to discrete prescription schedules (`HD_ST`, `CIC`, `HD_WS`). This bloated the feature matrix from 107 raw concepts to 184 columns, introducing extreme sparsity.
3. **Zero-Variance Feature Bloat**: Constant features (`total_hd_time` at 240.0 min, `txIntervalMin` at 2640.0 min, `Base` at 2.0) were retained and expanded into 6 dummy columns despite containing zero clinical contrast.

These customized transformations created maintenance bottlenecks, heightened overfitting risk, and obscured benchmark interpretability.

## Decision
We adopt a **Clean-Slate Minimalist Preprocessing Architecture** grounded in first principles:

1. **Abolish All Complex Pruning**:
   - Discontinue PCA multivariate outlier filtering ($T^2$ and Jackson-Mudholkar SPE).
   - Discontinue complex deterministic physiological filtering.
   - Retain all 4,029 training observations in the training split.

2. **Unified Dual-Pipeline ColumnTransformer**:
   - **Numerical Features** (Continuous, Ordinal, Discrete Counts & Dosages, ~50 columns):
     Processed via `Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])`.
     Eliminates KNNImputer and ad-hoc dosage indicator logic.
   - **Categorical Features** (33 binary comorbidities, binary clinical flags, nominal factors, ~35 columns):
     Processed via `OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False)`.
     Standardizes all nominal features under a single uniform encoder.
   - **Zero-Variance Pruning**:
     Drop `total_hd_time`, `txIntervalMin`, and `Base` at the pipeline entry.

3. **Immutable Stratified Group 5-Fold Partitioning**:
   - Continue strictly partitioning by `PatientID` via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the training split, stratified by `is_death_3yr`.
   - Guarantees zero patient leakage across folds ($\text{PatientID}_{\text{fold}_i} \cap \text{PatientID}_{\text{fold}_j} = \emptyset$) while maintaining balanced event rates across folds.

4. **Zero-Deletion Test Set**:
   - The uncurated test set ($N=1,112$) is 100% preserved and transformed exclusively using parameters fitted on the training split.

## Consequences
- **Code Simplicity**: Preprocessing implementation is reduced from over 1,100 lines of complex custom classes to a clean, transparent, maintainable Scikit-Learn script under 150 lines.
- **Dimensionality Reduction**: The feature matrix is consolidated from 184 sparse columns to ~80 dense, meaningful features.
- **Reproducibility & Robustness**: Standard tabular models (GBDTs, linear models, neural nets) receive a clean, standardized feature matrix without custom transformation artifacts.
