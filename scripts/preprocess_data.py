"""Module: preprocess_data
Stage: Script
Author: KafuuChino
Date: 2026-11-03
Description: End-to-end rolling 3-year cohort minimalist preprocessing pipeline.
Following ADR-0001 (Leakage Quarantine) and ADR-0002 (Clean-Slate Minimalist).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Add src to sys.path
sys_path_root = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(sys_path_root.resolve()))

from agilab_lib.preprocessing import (  # noqa: E402
    CV_FOLD_COLUMN,
    LABEL_COLUMN_3YR,
    build_preprocessor,
    engineer_features,
    load_longitudinal_cohort,
    partition_stratified_group_5fold,
    quarantine_target_leakage,
    split_patient_cohort,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Hemodialysis Clean-Slate Preprocessing Pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to Kidit_Master_Baseline_V2.xlsx.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save processed Parquet datasets.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute end-to-end rolling 3-year minimalist preprocessing."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent

    # 1. Resolve Data Path
    if args.data_path:
        data_path = Path(args.data_path)
    else:
        data_path = project_root / "data" / "Kidit_Master_Baseline_V2.xlsx"

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else project_root / "data" / "processed"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AGILAB MedicalAI: Clean-Slate Minimalist Preprocessing Pipeline")
    print("=" * 70)
    print(f"[INFO] Input Data: {data_path.resolve()}")
    print(f"[INFO] Output Dir: {output_dir.resolve()}")

    # 2. Load Cohort
    print("\n[Step 1/5] Loading longitudinal panel and constructing 3-year cohort...")
    cohort_df = load_longitudinal_cohort(data_path)
    n_cohort = len(cohort_df)
    n_patients = cohort_df["PatientID"].nunique()
    death_cnt = int(cohort_df[LABEL_COLUMN_3YR].sum())
    print(
        f"  [OK] Valid rolling 3-year cohort: {n_cohort} records across "
        f"{n_patients} unique patients."
    )
    print(
        f"  [OK] Overall 3-Year Mortality: {death_cnt} Deceased "
        f"({death_cnt / n_cohort:.2%})"
    )

    # 3. Patient Group Split (80/20)
    print("\n[Step 2/5] Partitioning cohort strictly by PatientID (80/20)...")
    train_raw, test_raw = split_patient_cohort(
        cohort_df, train_size=0.80, random_state=42
    )
    train_p = set(train_raw["PatientID"])
    test_p = set(test_raw["PatientID"])
    assert len(train_p.intersection(test_p)) == 0, "Identity leakage detected!"
    print(
        f"  [OK] Train Split: {len(train_raw)} records ({len(train_p)} patients, "
        f"Mortality: {train_raw[LABEL_COLUMN_3YR].mean():.2%})"
    )
    print(
        f"  [OK] Test Split:  {len(test_raw)} records ({len(test_p)} patients, "
        f"Mortality: {test_raw[LABEL_COLUMN_3YR].mean():.2%})"
    )
    print("  [OK] Patient Disjointness Check Passed: Train ∩ Test == ∅")

    # 4. Feature Engineering & Leakage Quarantine
    print("\n[Step 3/5] Engineering clinical features and quarantining leakage...")
    train_eng = engineer_features(train_raw)
    test_eng = engineer_features(test_raw)

    train_feat, _, train_y = quarantine_target_leakage(train_eng)
    test_feat, _, test_y = quarantine_target_leakage(test_eng)
    print(
        f"  [OK] Candidate Features entering preprocessor: {train_feat.shape[1]} cols"
    )

    # 5. Fit Preprocessor on Train & Transform Both
    print("\n[Step 4/5] Fitting ColumnTransformer on Train & transforming Test...")
    preprocessor = build_preprocessor()
    preprocessor.fit(train_feat)

    feature_names = preprocessor.get_feature_names_out()
    train_transformed = preprocessor.transform(train_feat)
    test_transformed = preprocessor.transform(test_feat)

    train_out_df = pd.DataFrame(
        train_transformed,
        columns=feature_names,
        index=train_feat.index,
    )
    test_out_df = pd.DataFrame(
        test_transformed,
        columns=feature_names,
        index=test_feat.index,
    )

    # Attach target
    train_out_df[LABEL_COLUMN_3YR] = train_y.values
    test_out_df[LABEL_COLUMN_3YR] = test_y.values

    # Compute Stratified Group 5-Fold on Train
    print("\n[Step 5/5] Partitioning Train into immutable Stratified Group 5 Folds...")
    fold_indices = partition_stratified_group_5fold(
        train_raw, group_col="PatientID", target_col=LABEL_COLUMN_3YR
    )
    train_out_df[CV_FOLD_COLUMN] = fold_indices

    # Quality Checks
    assert train_out_df.isna().sum().sum() == 0, "NaN found in transformed train set!"
    assert test_out_df.isna().sum().sum() == 0, "NaN found in transformed test set!"

    # Save Datasets
    train_parquet_path = output_dir / "train_cleaned_rolling_3yr.parquet"
    test_parquet_path = output_dir / "test_uncurated_rolling_3yr.parquet"
    folds_csv_path = output_dir / "train_cv_folds.csv"

    train_out_df.to_parquet(train_parquet_path, index=False)
    test_out_df.to_parquet(test_parquet_path, index=False)

    year_series = (
        train_raw["報告年度"]
        if "報告年度" in train_raw.columns
        else train_raw.get("year", pd.Series(0, index=train_raw.index))
    )
    audit_df = pd.DataFrame(
        {
            "record_id": [
                f"{pid}_{yr}"
                for pid, yr in zip(train_raw["PatientID"], year_series)
            ],
            "PatientID": train_raw["PatientID"].values,
            "year": year_series.values,
            LABEL_COLUMN_3YR: train_y.values,
            CV_FOLD_COLUMN: fold_indices,
        }
    )
    audit_df.to_csv(folds_csv_path, index=False)

    print("\n" + "=" * 70)
    print("SUCCESS: Clean-Slate Preprocessing Pipeline Complete!")
    print("=" * 70)
    print(f"  [Output] Train Matrix: {train_out_df.shape} -> {train_parquet_path}")
    print(f"  [Output] Test Matrix:  {test_out_df.shape}  -> {test_parquet_path}")
    print(f"  [Output] Fold Audit:   {audit_df.shape}     -> {folds_csv_path}")

    # Print Fold Distribution
    print("\n[Audit] 5-Fold Stratified Group Distribution:")
    for f in range(5):
        f_mask = train_out_df[CV_FOLD_COLUMN] == f
        f_n = int(f_mask.sum())
        f_d = int(train_out_df.loc[f_mask, LABEL_COLUMN_3YR].sum())
        f_p = train_raw.loc[f_mask.values, "PatientID"].nunique()
        print(
            f"  Fold {f}: N = {f_n:4d} | Patients = {f_p:3d} | "
            f"Deaths = {f_d:3d} ({f_d / f_n:.2%})"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
