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

**Clean-Slate Minimalist Preprocessing (極簡第一原理前處理體系)**:
A transparent, industry-standard tabular preprocessing architecture based on Scikit-Learn `ColumnTransformer`. Continuous, ordinal, and discrete numerical biomarkers are transformed via median imputation and standard scaling; categorical features and clinical history flags are transformed via uniform binary/one-hot encoding. Drops zero-variance constants and bans fragile custom per-variable branches.
_Avoid_: Heuristic pruning, multi-stage PCA outlier removal, variable-specific KNN imputation

**Stratified Group 5-Fold Partitioning (分層分群五折交叉驗證)**:
A pre-computed 5-fold cross-validation partition on the training set ($N=4,029$) constructed using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, where patient identifiers (`PatientID`) strictly define non-overlapping groups and 3-year mortality (`is_death_3yr`) enforces balanced event rates across all folds.
_Avoid_: Dynamic on-the-fly cross-validation, unstratified patient grouping

**11-Algorithm Benchmark Suite (11 演算法基準模型套件)**:
A standardized evaluation battery of 11 diverse classifiers (CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, MLP, ResNet, FT-Transformer, Logistic Regression, etc.) trained on the rolling dynamic hemodialysis panel to benchmark discrimination, calibration, and clinical utility.
_Avoid_: Single-model search, arbitrary model cherry-picking
