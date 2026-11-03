"""Module: test_preprocessing
Stage: Tests
Author: KafuuChino
Date: 2026-11-03
Description: Unit tests for minimalist clean-slate preprocessing pipeline
following ADR-0001 (Leakage Quarantine) and ADR-0002 (Clean-Slate Minimalist).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure worktree src is prioritized
src_path = str(Path(__file__).resolve().parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from agilab_lib.preprocessing import (  # noqa: E402
    CONSTANT_COLUMNS_TO_DROP,
    CV_FOLD_COLUMN,
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN_3YR,
    engineer_features,
    partition_stratified_group_5fold,
    quarantine_target_leakage,
    split_patient_cohort,
)

_test_root = Path(__file__).resolve().parent.parent
DATA_PATH = _test_root / "data" / "Kidit_Master_Baseline_V2.xlsx"


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Create a synthetic cohort DataFrame for testing transformations."""
    return pd.DataFrame(
        {
            "PatientID": [101, 101, 102, 103, 104],
            "year": [2011, 2012, 2013, 2014, 2015],
            "index_date": pd.date_range("2011-01-01", periods=5, freq="YS"),
            "First_HD_date": pd.to_datetime(["2009-01-01"] * 5),
            "SKH_hd_date": pd.to_datetime(["2009-06-01"] * 5),
            "before_hd_weight": [60.0, 62.0, 70.0, 55.0, 80.0],
            "after_hd_weight": [58.0, 60.5, 68.0, 54.0, 77.0],
            "K": [4.0, 2.1, 4.5, 3.8, 5.0],
            "HD_ST": [4.0, 3.5, 0.0, 6.0, 34.0],
            "is_death_3yr": [0, 1, 0, 1, 0],
            "total_hd_time": [240.0] * 5,
            "txIntervalMin": [2640.0] * 5,
            "Base": [2.0] * 5,
            "死亡日期": [np.nan, "2013-05-01", np.nan, "2015-08-01", np.nan],
        }
    )


def test_engineer_features_calculations(sample_raw_df: pd.DataFrame) -> None:
    """Test feature engineering calculations and sanitization rules."""
    eng_df = engineer_features(sample_raw_df)

    # 1. Vintage derived and >= 0
    assert "dialysis_vintage_years" in eng_df.columns
    assert (eng_df["dialysis_vintage_years"] >= 0.0).all()

    # 2. Ultrafiltration derived and post-weight dropped
    assert "ultrafiltration" in eng_df.columns
    assert "uf_ratio" in eng_df.columns
    assert "after_hd_weight" not in eng_df.columns
    assert np.allclose(eng_df["ultrafiltration"].values, [2.0, 1.5, 2.0, 1.0, 3.0])

    # 3. Extreme hypokalemia flagged
    assert "is_extreme_hypokalemia" in eng_df.columns
    assert eng_df.loc[1, "is_extreme_hypokalemia"] == 1
    assert eng_df.loc[0, "is_extreme_hypokalemia"] == 0

    # 4. HD_ST sanitized: 0.0, 6.0, 34.0 converted to NaN
    assert eng_df.loc[0, "HD_ST"] == 4.0
    assert eng_df.loc[1, "HD_ST"] == 3.5
    assert pd.isna(eng_df.loc[2, "HD_ST"])
    assert pd.isna(eng_df.loc[3, "HD_ST"])
    assert pd.isna(eng_df.loc[4, "HD_ST"])

    # 5. Raw date columns dropped
    assert "First_HD_date" not in eng_df.columns
    assert "SKH_hd_date" not in eng_df.columns


def test_quarantine_target_leakage_and_constants(sample_raw_df: pd.DataFrame) -> None:
    """Test that all future leakage and zero-variance constant columns are dropped."""
    eng_df = engineer_features(sample_raw_df)
    feat_df, leak_df, target_s = quarantine_target_leakage(eng_df)

    # Check leakage quarantined
    assert "死亡日期" in leak_df.columns
    assert "死亡日期" not in feat_df.columns

    # Check constants dropped
    for c in CONSTANT_COLUMNS_TO_DROP:
        assert c not in feat_df.columns

    # Check identifiers dropped
    for c in IDENTIFIER_COLUMNS:
        assert c not in feat_df.columns

    # Check target
    assert (target_s.values == sample_raw_df["is_death_3yr"].values).all()


def test_split_patient_cohort_disjoint() -> None:
    """Test that patient group splitting produces strictly disjoint patient sets."""
    df = pd.DataFrame(
        {
            "PatientID": [1, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10],
            "year": [
                2010,
                2011,
                2010,
                2011,
                2012,
                2013,
                2014,
                2015,
                2010,
                2011,
                2012,
                2013,
                2014,
            ],
            "is_death_3yr": [0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1],
        }
    )
    train_df, test_df = split_patient_cohort(df, train_size=0.80, random_state=42)
    train_pts = set(train_df["PatientID"])
    test_pts = set(test_df["PatientID"])

    assert len(train_pts.intersection(test_pts)) == 0, "Patient leakage across splits!"
    assert len(train_df) + len(test_df) == len(df)


def test_partition_stratified_group_5fold() -> None:
    """Test 5-fold partition produces valid fold indices and disjoint patient groups."""
    df = pd.DataFrame(
        {
            "PatientID": [i for i in range(100) for _ in range(2)],
            "is_death_3yr": [i % 5 == 0 for i in range(100) for _ in range(2)],
        }
    )
    folds = partition_stratified_group_5fold(
        df, group_col="PatientID", target_col="is_death_3yr"
    )

    assert len(folds) == len(df)
    assert set(np.unique(folds)) == {0, 1, 2, 3, 4}

    # Verify no patient spans multiple folds
    df["fold"] = folds
    pt_fold_counts = df.groupby("PatientID")["fold"].nunique()
    assert (pt_fold_counts == 1).all(), "Patient spans multiple cross-validation folds!"


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Master Excel dataset not available")
def test_generated_parquet_datasets_integrity() -> None:
    """Verify integrity of generated clean-slate parquet datasets."""
    train_path = _test_root / "data" / "processed" / "train_cleaned_rolling_3yr.parquet"
    test_path = _test_root / "data" / "processed" / "test_uncurated_rolling_3yr.parquet"
    audit_path = _test_root / "data" / "processed" / "train_cv_folds.csv"

    assert train_path.exists(), "train_cleaned_rolling_3yr.parquet does not exist!"
    assert test_path.exists(), "test_uncurated_rolling_3yr.parquet does not exist!"
    assert audit_path.exists(), "train_cv_folds.csv does not exist!"

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    audit_df = pd.read_csv(audit_path)

    # 1. Row counts
    assert len(train_df) == 4029, (
        f"Expected 4,029 training records, got {len(train_df)}"
    )
    assert len(test_df) == 1112, f"Expected 1,112 test records, got {len(test_df)}"
    assert len(audit_df) == 4029, f"Expected 4,029 audit records, got {len(audit_df)}"

    # 2. Zero NaNs
    assert train_df.isna().sum().sum() == 0, "Train matrix contains NaNs!"
    assert test_df.isna().sum().sum() == 0, "Test matrix contains NaNs!"

    # 3. Target and fold column presence
    assert LABEL_COLUMN_3YR in train_df.columns
    assert LABEL_COLUMN_3YR in test_df.columns
    assert CV_FOLD_COLUMN in train_df.columns
    assert CV_FOLD_COLUMN not in test_df.columns

    # 4. Feature dimension match
    feature_cols_train = [
        c for c in train_df.columns if c not in [LABEL_COLUMN_3YR, CV_FOLD_COLUMN]
    ]
    feature_cols_test = [c for c in test_df.columns if c not in [LABEL_COLUMN_3YR]]
    assert feature_cols_train == feature_cols_test, (
        "Feature columns mismatch between Train and Test!"
    )
    assert len(feature_cols_train) == 143, (
        f"Expected 143 features, got {len(feature_cols_train)}"
    )
