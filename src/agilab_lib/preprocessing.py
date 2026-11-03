"""Module: preprocessing
Stage: Library
Author: KafuuChino
Date: 2026-11-03
Description: Minimalist clean-slate preprocessing for hemodialysis rolling
3-year mortality, following ADR-0001 (Leakage Quarantine) and ADR-0002.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

# Excluded target leakage and future follow-up columns (ADR-0001)
TARGET_LEAKAGE_COLUMNS: list[str] = [
    "死亡日期",
    "死亡原因大類",
    "死亡原因細類",
    "是否離開本院",
    "離開途徑",
    "離開年度",
    "轉院原因",
    "轉至何院所",
    "最終醫療狀態",
    "腎移植日期",
    "出現年度數",
    "最後出現年度",
]

# Non-predictive identification columns
IDENTIFIER_COLUMNS: list[str] = [
    "PatientID",
    "year",
    "index_date",
    "報告年度",
    "首次出現年度",
    "醫療狀態",
]

# Zero-variance constant columns to drop at intake (ADR-0002)
CONSTANT_COLUMNS_TO_DROP: list[str] = [
    "total_hd_time",
    "txIntervalMin",
    "Base",
]

# Features with >20% missingness discarded per clinical specification
HIGH_MISSING_DROPS: list[str] = [
    "CaXP",
    "totalCa",
    "ionizedCa",
    "AVF_L",
    "AVG_L",
    "PC_CathL",
    "HcvRna",
    "EPOType",
]

# Primary prediction labels and partition constants
LABEL_COLUMN: str = "is_death"
LABEL_COLUMN_3YR: str = "is_death_3yr"
CV_N_SPLITS: int = 5
CV_RANDOM_STATE: int = 42
CV_FOLD_COLUMN: str = "fold"

# 33 Comorbidity binary indicators (0 missing in Kidit registry)
COMORBIDITY_COLUMNS: list[str] = [
    "CHF",
    "MI",
    "LVH",
    "Stroke",
    "PTX",
    "Hepatitis_LC",
    "Cirrhosis",
    "Cancer",
    "TB",
    "GI_bleeding",
    "Neuropathy",
    "Renal_osteodystrophy",
    "Carpal_tunnel",
    "Asthma",
    "Uremic_derm",
    "Hydrothorax",
    "Ascites",
    "Cachexia",
    "Hypertension",
    "CAD",
    "Cardiomyopathy",
    "DM",
    "COPD",
    "GERD",
    "Other_comorbidity",
    "Hemiplegia",
    "AIDS",
    "Metastasis",
    "Gout",
    "Hyperlipidemia",
    "Dementia",
    "Chemo_treatment",
    "Nonrenal_anemia",
]

# Categorical features for uniform One-Hot encoding (drop="if_binary")
CATEGORICAL_COLUMNS: list[str] = [
    "sex",
    "blood_type",
    "marriage",
    "Dialysis_type",
    "AC",
    "isEPO",
    "AVF",
    "AVG",
    "PC_Cath",
    "ST_Cath",
    "Hx_HD",
    "Hx_PD",
    "CKD",
    "ParaTx",
    "VitD",
    "Antihypert",
    "IronSupp",
    "HBsAg",
    "Anti_HCV",
    "is_extreme_hypokalemia",
] + COMORBIDITY_COLUMNS

# Numerical features for uniform Median Imputation + StandardScaler
NUMERICAL_COLUMNS: list[str] = [
    "age",
    "before_hd_weight",
    "ultrafiltration",
    "uf_ratio",
    "dialysis_vintage_years",
    "Kt_V",
    "Kt_V_Gotch",
    "URR_auto",
    "nPCR",
    "TACurea",
    "Creatinine",
    "Albumin",
    "Hbc",
    "Hct",
    "MCV",
    "Platelet",
    "WBC",
    "RBC",
    "Total_protein",
    "AST",
    "ALT",
    "Alkaline_P",
    "Total_Bilirubin",
    "Cholesterol",
    "Triglyceride",
    "Glucose_AC",
    "before_hd_BUN",
    "after_hd_BUN",
    "nextTxPreBUN",
    "Fe",
    "TIBC",
    "Ferritin",
    "Al",
    "Uric_acid",
    "Na",
    "K",
    "P",
    "PTH",
    "Tranferrin_saturation",
    "BFR",
    "DFR",
    "HD_MSA",
    "HD_ST",
    "HD_WS",
    "CIC",
    "Comorb_Count",
    "ID_U",
    "MD_U",
    "education",
    "genAssess",
    "actAssess",
]


def load_longitudinal_cohort(
    filepath: Path | str,
    panel_sheet: str = "02_逐年面板",
    outcomes_sheet: str = "03_結局與去向",
    header: int = 2,
) -> pd.DataFrame:
    """Load longitudinal panel and construct rolling 3-year mortality cohort.

    Merges annual records with outcome tracking, computes days to death,
    and derives the rolling 3-year mortality label:
    - 1: Confirmed death within [0, 1095] days.
    - 0: Confirmed survival past 3 years (最後出現年度 >= 報告年度 + 3).
    Observations with unconfirmed < 3-year follow-up without death are excluded.

    Args:
        filepath: Path to Kidit_Master_Baseline_V2.xlsx.
        panel_sheet: Sheet name for longitudinal annual panel.
        outcomes_sheet: Sheet name for outcomes and tracking.
        header: 0-indexed header row number (default 2).

    Returns:
        pd.DataFrame containing valid dynamic longitudinal observations.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found at {filepath}")

    df_panel = pd.read_excel(path, sheet_name=panel_sheet, header=header)
    df_outcomes = pd.read_excel(path, sheet_name=outcomes_sheet, header=header)

    merged = pd.merge(df_panel, df_outcomes, on="PatientID", how="left")

    death_date = pd.to_datetime(merged["死亡日期"], errors="coerce")
    index_date = pd.to_datetime(merged["index_date"], errors="coerce")
    days_to_death = (death_date - index_date).dt.days

    year_col = "報告年度" if "報告年度" in merged.columns else "year"
    last_year_col = "最後出現年度"

    is_death_3yr = (days_to_death >= 0) & (days_to_death <= 1095)
    confirmed_surv = (~is_death_3yr) & (merged[last_year_col] >= merged[year_col] + 3)

    valid_mask = is_death_3yr | confirmed_surv
    cohort_df = merged[valid_mask].copy()
    cohort_df[LABEL_COLUMN_3YR] = is_death_3yr[valid_mask].astype(int)

    return cohort_df


def split_patient_cohort(
    df: pd.DataFrame,
    train_size: float = 0.80,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition longitudinal records strictly by PatientID to prevent leakage.

    Args:
        df: Cohort DataFrame containing 'PatientID'.
        train_size: Proportion of patient groups for training (default 0.80).
        random_state: Random state seed for reproducibility (default 42).

    Returns:
        Tuple of (train_df, test_df).
    """
    gss = GroupShuffleSplit(
        n_splits=1,
        train_size=train_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(gss.split(df, groups=df["PatientID"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Perform essential clinical feature engineering and sanitization.

    1. Computes dialysis vintage in fractional years (clamped >= 0.0).
    2. Decouples interdialytic weight: derives ultrafiltration and uf_ratio.
    3. Flags extreme hypokalemia (K < 2.5 mEq/L).
    4. Sanitizes non-physiological values in HD_ST (0.0, 6.0, 34.0 -> NaN).
    5. Drops raw date fields and coupled post-dialysis weight.

    Args:
        df: Input DataFrame with raw baseline and date fields.

    Returns:
        DataFrame with engineered features added and collinear raw fields removed.
    """
    df_eng = df.copy()

    # Time derivation: Dialysis Vintage
    if "index_date" in df_eng.columns:
        index_date = pd.to_datetime(df_eng["index_date"], errors="coerce")
        first_hd = (
            pd.to_datetime(df_eng["First_HD_date"], errors="coerce")
            if "First_HD_date" in df_eng.columns
            else pd.Series(pd.NaT, index=df_eng.index)
        )
        skh_hd = (
            pd.to_datetime(df_eng["SKH_hd_date"], errors="coerce")
            if "SKH_hd_date" in df_eng.columns
            else pd.Series(pd.NaT, index=df_eng.index)
        )
        effective_start = first_hd.fillna(skh_hd)
        vintage_days = (index_date - effective_start).dt.total_seconds() / 86400.0
        df_eng["dialysis_vintage_years"] = (vintage_days / 365.25).clip(lower=0.0)

    # Weight Decoupling: Ultrafiltration
    if "before_hd_weight" in df_eng.columns and "after_hd_weight" in df_eng.columns:
        uf = df_eng["before_hd_weight"] - df_eng["after_hd_weight"]
        uf_clamped = uf.clip(lower=0.0)
        df_eng["ultrafiltration"] = uf_clamped
        df_eng["uf_ratio"] = uf_clamped / df_eng["before_hd_weight"].replace(0, np.nan)
        df_eng = df_eng.drop(columns=["after_hd_weight"])

    # Extreme potassium warning flag
    if "K" in df_eng.columns:
        df_eng["is_extreme_hypokalemia"] = (
            (df_eng["K"] < 2.5) & df_eng["K"].notna()
        ).astype(int)

    # Value-level sanitization for HD_ST (unphysiological recording errors)
    if "HD_ST" in df_eng.columns:
        bad_hd_st = df_eng["HD_ST"].isin([0.0, 6.0, 34.0])
        df_eng.loc[bad_hd_st, "HD_ST"] = np.nan

    # Drop raw date columns
    for date_col in ["First_HD_date", "SKH_hd_date"]:
        if date_col in df_eng.columns:
            df_eng = df_eng.drop(columns=[date_col])

    return df_eng


def quarantine_target_leakage(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Segregate post-baseline outcomes and constants to prevent leakage.

    Args:
        df: Raw or engineered DataFrame.

    Returns:
        Tuple of (candidate_features_df, quarantined_df, target_series).
    """
    if LABEL_COLUMN_3YR in df.columns:
        target = df[LABEL_COLUMN_3YR].copy()
    elif LABEL_COLUMN in df.columns:
        target = df[LABEL_COLUMN].copy()
    else:
        target = pd.Series(dtype=int, index=df.index)

    leakage_present = [c for c in TARGET_LEAKAGE_COLUMNS if c in df.columns]
    quarantine_df = df[leakage_present].copy()

    drop_cols = set(
        leakage_present
        + IDENTIFIER_COLUMNS
        + CONSTANT_COLUMNS_TO_DROP
        + HIGH_MISSING_DROPS
        + [LABEL_COLUMN, LABEL_COLUMN_3YR]
    )
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    candidate_features = df.drop(columns=cols_to_drop).copy()

    return candidate_features, quarantine_df, target


class DiscreteConstraintTransformer(BaseEstimator, TransformerMixin):
    """Enforce discrete and ordinal constraints on KNN-imputed numerical features.

    Ensures that ordinal Functional Scales and Discrete prescription variables
    do not retain fractional / continuous values post-imputation:
    - education: rounded and clamped to [1, 5]
    - genAssess: rounded and clamped to [1, 9]
    - actAssess: rounded to nearest multiple of 10, clamped to [20, 100]
    - Comorb_Count: rounded to non-negative integer [0, 33]
    - HD_WS: rounded to integer [1, 4]
    - CIC: mapped to nearest valid formulation in {2.5, 3.0, 3.5}
    - ID_U, MD_U: rounded to non-negative integer
    - Continuous features: left untouched
    """

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        self.feature_names = feature_names

    def fit(self, X: Any, y: Any = None) -> DiscreteConstraintTransformer:  # noqa: N803
        return self

    def transform(self, X: Any) -> np.ndarray:  # noqa: N803
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        elif self.feature_names is not None:
            df = pd.DataFrame(X, columns=list(self.feature_names))
        else:
            return np.asarray(X)

        if "education" in df.columns:
            df["education"] = df["education"].round().clip(1, 5)
        if "genAssess" in df.columns:
            df["genAssess"] = df["genAssess"].round().clip(1, 9)
        if "actAssess" in df.columns:
            df["actAssess"] = (df["actAssess"] / 10.0).round().clip(2, 10) * 10.0

        if "Comorb_Count" in df.columns:
            df["Comorb_Count"] = df["Comorb_Count"].round().clip(0, 33)
        if "HD_WS" in df.columns:
            df["HD_WS"] = df["HD_WS"].round().clip(1, 4)
        if "ID_U" in df.columns:
            df["ID_U"] = df["ID_U"].round().clip(lower=0)
        if "MD_U" in df.columns:
            df["MD_U"] = df["MD_U"].round().clip(lower=0)

        if "CIC" in df.columns:
            valid_cic = np.array([2.5, 3.0, 3.5])
            df["CIC"] = df["CIC"].apply(
                lambda val: valid_cic[np.argmin(np.abs(valid_cic - val))]
            )

        return df.values

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=str)
        if self.feature_names is not None:
            return np.asarray(self.feature_names, dtype=str)
        return np.array([])


def build_preprocessor(
    numerical_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
    n_knn_neighbors: int = 5,
) -> ColumnTransformer:
    """Build Scikit-Learn ColumnTransformer pipeline with KNN imputation.

    - Nominal: OneHotEncoder(drop='if_binary', handle_unknown='ignore').
    - Numerical (Continuous, Ordinal, Discrete):
      KNNImputer(weights='distance') -> DiscreteConstraintTransformer -> StandardScaler.

    Args:
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.
        n_knn_neighbors: Number of nearest neighbors for KNNImputer (default 5).

    Returns:
        Configured ColumnTransformer instance.
    """
    num_cols = (
        list(numerical_cols) if numerical_cols is not None else list(NUMERICAL_COLUMNS)
    )
    cat_cols = (
        list(categorical_cols)
        if categorical_cols is not None
        else list(CATEGORICAL_COLUMNS)
    )

    num_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                KNNImputer(
                    n_neighbors=n_knn_neighbors,
                    weights="distance",
                ),
            ),
            (
                "constraint",
                DiscreteConstraintTransformer(feature_names=num_cols),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            (
                "cast",
                FunctionTransformer(
                    lambda x: pd.DataFrame(x).astype(str),
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def partition_stratified_group_5fold(
    df: pd.DataFrame,
    group_col: str = "PatientID",
    target_col: str = LABEL_COLUMN_3YR,
    n_splits: int = CV_N_SPLITS,
    random_state: int = CV_RANDOM_STATE,
) -> np.ndarray:
    """Partition dataset into immutable 5 folds grouped by patient,
    stratified by target.

    Args:
        df: Training DataFrame containing group_col and target_col.
        group_col: Patient identifier column for disjoint groups.
        target_col: Binary target column for event-rate stratification.
        n_splits: Number of cross-validation folds (default 5).
        random_state: Random state seed (default 42).

    Returns:
        np.ndarray of shape (len(df),) with fold indices in [0, n_splits - 1].
    """
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_assignments = np.zeros(len(df), dtype=np.int8)
    groups = df[group_col].values
    y = df[target_col].values

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, y=y, groups=groups)):
        fold_assignments[val_idx] = fold_idx

    return fold_assignments
