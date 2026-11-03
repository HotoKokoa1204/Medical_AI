# ADR-0001: Baseline Data Preprocessing, Sanity Bounds, and Leakage Prevention

## Context

The Kidit longitudinal cohort (`Kidit_Master_Baseline_V2.xlsx`) contains 1,810 baseline maintenance hemodialysis patients with 131 heterogeneous variables. Exploratory audits revealed:
1. Significant target leakage risk from post-baseline follow-up and mortality classification fields.
2. High collinearity ($r = 0.992$) between pre-dialysis and post-dialysis weight, which distorts regression coefficients and doubles variance weights in PCA.
3. Software artifacts in LIS export where 8 patients had physiologically impossible $Kt/V < 0.5$ (e.g. $0.04$) despite concurrent 80% urea clearance ($\text{BUN}_{\text{pre}} 31 \to \text{BUN}_{\text{post}} 6$).
4. Categorical missingness across demographics (e.g. 23% missing in blood type) alongside mixed Chinese/English binary status flags.

## Decision

1. **Target Leakage Quarantine**: Strict segregation of all 10 post-baseline event fields (`死亡日期`, `死亡原因大類`, `死亡原因細類`, `是否離開本院`, `離開年度`, `離開途徑`, `轉院原因`, `轉至何院所`, `最終醫療狀態`, `腎移植日期`) from candidate feature tables.
2. **Clinical Sanity Bounds**: Reject $Kt/V < 0.5$ as software calculation artifacts by converting to `NaN` and imputing with median baseline values.
3. **Collinearity Decoupling**: Retain baseline `before_hd_weight`, drop `after_hd_weight`, and engineer orthogonal clinical features: `ultrafiltration` (fluid removed) and `uf_ratio` (percentage fluid load).
4. **Categorical & Missing Strategy**: Standardize binary flags to numeric $0/1$, and apply One-Hot Encoding with explicit Missing Dummies (`dummy_na=True`) for multi-class variables to preserve informative non-random missing patterns.
5. **Vintage Imputation**: Derive `dialysis_vintage_years` with fallback to `SKH_hd_date` when `First_HD_date` is unrecorded.

## Consequences

- Machine learning and survival models are protected against artificial 100% predictive leakage.
- PCA principal components will represent true multivariate biological axes without weight-scale inflation or outlier distortion.
- Feature tables are reproducible, medically grounded, and aligned with nephrology guidelines.
