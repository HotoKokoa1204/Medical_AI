# MedicalAI (Hemodialysis Prognosis Context)

This context defines the ubiquitous language and domain concepts for clinical data preprocessing, feature engineering, exploratory data analysis, and dynamic predictive modeling based on the Kidit longitudinal hemodialysis registry (2010–2025).

## Language

**Baseline Year (基準年)**:
The initial calendar year in which a patient first enters the annual hemodialysis reporting system, representing their baseline clinical, demographic, and laboratory state.
_Avoid_: First year, intake year

**Rolling Three-Year Mortality Window (滑動三年期死亡預測窗口)**:
A dynamic prognostic setup where each annual observation at year $t$ predicts whether the patient will experience all-cause mortality within the subsequent 1,095 days ($t \to t+3$), expanding usable longitudinal panel records while strictly requiring $\ge 3$ years of potential follow-up.
_Avoid_: Static mortality, cumulative death rate

**Patient-Level Grouped Split (病患級分群分割)**:
A data partitioning protocol ensuring that all longitudinal records belonging to the same unique `PatientID` are assigned exclusively to either the training set or the testing set, preventing within-subject identity leakage.
_Avoid_: Random row split, patient-mixed partition

**Dialysis Vintage (透析資歷)**:
The accumulated duration of time (expressed in fractional years) from a patient's first lifelong hemodialysis session date (`First_HD_date`) to the current assessment date (`index_date`).
_Avoid_: Dialysis age, treatment duration

**Ultrafiltration Volume (單次脫水量)**:
The net fluid weight removed during an individual hemodialysis session, calculated as pre-dialysis weight minus post-dialysis weight (`before_hd_weight - after_hd_weight`).
_Avoid_: Weight loss, fluid removal

**Ultrafiltration Ratio (脫水率)**:
The relative proportion of fluid removed during dialysis normalized to pre-dialysis body weight (`Ultrafiltration / before_hd_weight`), measuring interdialytic fluid burden.
_Avoid_: Dehydration rate, weight drop ratio

**Kt/V (透析充分性指標)**:
A dimensionless kinetic index quantifying fractional urea clearance per dialysis treatment ($K \times t / V$).
_Avoid_: Clearance rate, dialysis ratio

**Target Leakage (目標洩漏)**:
The erroneous inclusion of downstream clinical outcome events, transfer details, or post-baseline cause-of-death indicators within predictive feature sets, leading to spurious predictive accuracy.
_Avoid_: Data cheating, future bias

**Uncurated Test Set (未刪除測試集)**:
The evaluation subset ($N=1,112$) retained in its raw, unfiltered state to measure real-world clinical inference robustness against natural clinical artifacts and extreme conditions without data deletion.
_Avoid_: Clean test set, filtered evaluation set

**Clean-Slate Preprocessing Pipeline (四類尺度前處理管線)**:
A transparent, industry-standard tabular preprocessing architecture based on Scikit-Learn `ColumnTransformer`. Categorical features are encoded via uniform binary/one-hot encoding. Continuous, ordinal, and discrete numerical biomarkers are imputed via distance-weighted `KNNImputer(n_neighbors=5, weights="distance")`, with `DiscreteConstraintTransformer` enforcing strict discreteness (rounding and formulation snapping) on ordinal functional scales and discrete parameters (`CIC` snapped to {2.5, 3.0, 3.5}) without decimal leakage.
_Avoid_: Heuristic pruning, multi-stage PCA outlier removal, unconstrained fractional imputation

**Stratified Group 5-Fold Partitioning (分層分群五折交叉驗證)**:
A pre-computed 5-fold cross-validation partition on the training set ($N=4,029$) constructed using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, where patient identifiers (`PatientID`) strictly define non-overlapping groups and 3-year mortality (`is_death_3yr`) enforces balanced event rates across all folds.
_Avoid_: Dynamic on-the-fly cross-validation, unstratified patient grouping

**11-Algorithm Benchmark Zoo (11 演算法基準模型庫)**:
A standardized evaluation battery of 11 diverse baseline classifiers (Logistic Regression, KNN, GaussianNB, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, XGBoost, CatBoost, SVM) evaluated under stratified 5-fold cross-validation on pure clinical distribution to establish unadulterated baseline discrimination (ROC-AUC, PR-AUC) and calibration (Brier Score).
_Avoid_: 11 MoE models, arbitrary model cherry-picking

**Candidate Experts (候選專家模型)**:
Top-performing individual classifiers selected from the 11-Algorithm Benchmark Zoo that exhibit Pareto-optimal performance across discrimination (ROC-AUC) and calibration (Brier Score), designated to serve as specialized prediction heads within a subsequent Mixture of Experts architecture. Base experts strictly ingest raw tabular features ($X \in \mathbb{R}^{143}$) to preserve orthogonal decision thresholds (see ADR-0004).
_Avoid_: Unfiltered model pool, arbitrary expert assignment, latent-space expert training

**Mixture of Experts (MoE, 專家混合架構)**:
A composite multi-expert architecture where a Gating Network dynamically assigns sample-level routing weights across a Pareto-optimal subset of Candidate Experts conditioned on individual patient clinical state, enabling specialized prognostic risk assessment across distinct sub-phenotypes.
_Avoid_: 11 MoE models, homogeneous stacking

**Tabular VAE Representation (表格變分自動編碼器特徵表示)**:
A continuous 32-dimensional latent representation ($Z \in \mathbb{R}^{32}$) extracted by a frozen unsupervised Variational Autoencoder from 143 raw mixed features, filtering sparse binary comorbidity noise and non-informative variances before gating allocation. Strictly reserved for conditioning the Gating Network, never as base expert inputs (see ADR-0004).
_Avoid_: Raw tabular concatenation, uncompressed feature routing, base expert latent input

**Softmax Dynamic Gating Network (動態 Softmax 門控網絡)**:
A deep neural routing module with residual connections and layer normalization that ingests the concatenated 43-dimensional representation ($[Z \in \mathbb{R}^{32} \parallel P \in \mathbb{R}^{11}]$) and outputs normalized expert weights satisfying the partition of unity ($\sum_{i=1}^{11} g_i = 1, g_i \ge 0$).
_Avoid_: Hard routing, unnormalized score weighting, static ensemble averaging

**Logit Clamping (Logit 數值截斷穩定化)**:
An essential numerical bounding transformation truncating predicted model probabilities into the closed interval $[10^{-4}, 1 - 10^{-4}]$ prior to gating fusion and log-loss calculation, insulating against degenerate posterior saturation and numerical divergence ($\pm \infty$, `NaN`).
_Avoid_: Unbounded probability fusion, arbitrary probability clipping

**Convex Prediction Fusion (凸組合預測融合)**:
The final sample-level prognostic risk probability computed as the exact linear convex combination $\hat{p} = \sum_{i=1}^{11} g_i p_i$, preserving rigorous probability calibration bounds and clinical white-box transparency.
_Avoid_: Nonlinear stacking meta-classifier, heuristic weighted voting

**Multi-Objective Genetic Architecture Search (多目標遺傳架構搜尋)**:
An evolutionary optimization protocol based on NSGA-II that searches the joint discrete-continuous space of Candidate Expert selection masks ($\mathbf{m} \in \{0, 1\}^{11}$) and Gating Network hyperparameter bottlenecks ($d_z, d_h$) evaluated strictly on 5-fold cross-validation out-of-fold metrics.
_Avoid_: Single-objective grid search, brute-force expert enumeration, test-snooping HPO
