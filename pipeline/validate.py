"""Evaluate manually labelled validation_points.csv and save metrics to SQLite.

Computes confusion matrix, overall accuracy, macro precision, macro recall,
macro F1, and Cohen's kappa. Never invents metrics: exits cleanly without
writing fabricated numbers if true_label is still empty.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from pipeline.db import ValidationMetric, ValidationSample, get_session


def compute_metrics(df: pd.DataFrame) -> tuple:
    y_true = df["true_label"].astype(str).str.strip().str.lower()
    y_pred = df["predicted_label"].astype(str).str.strip().str.lower()
    labels = sorted(set(y_true.unique()) | set(y_pred.unique()))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "n_samples": float(len(df)),
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if len(labels) > 1 else 0.0,
    }
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    return metrics, cm_df


def main():
    parser = argparse.ArgumentParser(description="Validate predictions against manual labels.")
    parser.add_argument("--csv", type=Path, default=Path("data/validation_points.csv"))
    parser.add_argument("--db", type=Path, default=Path("data/landchange.db"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Validation CSV not found: {args.csv}")

    df = pd.read_csv(args.csv)
    required = {"region", "lat", "lon", "predicted_label", "true_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {args.csv}: {sorted(missing)}")

    # Keep only rows with non-empty manual true_label
    df["true_label_clean"] = df["true_label"].fillna("").astype(str).str.strip()
    labelled = df[df["true_label_clean"] != ""].copy()

    print(f"Found {len(labelled)}/{len(df)} manually labelled samples in {args.csv}.")
    if len(labelled) == 0:
        print(
            "No true_label values filled yet. Fill the 'true_label' column in "
            f"{args.csv} and re-run: python -m pipeline.validate"
        )
        return

    session, _ = get_session(args.db)
    try:
        # Save all sample rows into validation_samples
        session.query(ValidationSample).delete()
        for row in df.to_dict(orient="records"):
            tl = str(row["true_label_clean"]).strip().lower() or None
            session.add(
                ValidationSample(
                    region=str(row["region"]),
                    lat=float(row["lat"]),
                    lon=float(row["lon"]),
                    true_label=tl,
                    predicted_label=str(row["predicted_label"]).strip().lower(),
                )
            )

        # Clear old validation metrics and write fresh ones
        session.query(ValidationMetric).delete()

        args.outputs.mkdir(parents=True, exist_ok=True)
        all_metrics = {}
        confusion_matrices = {}

        # Overall (all regions combined)
        overall_m, overall_cm = compute_metrics(labelled)
        all_metrics["overall"] = overall_m
        confusion_matrices["overall"] = {
            "labels": overall_cm.index.tolist(),
            "matrix": overall_cm.values.tolist(),
        }
        overall_cm.to_csv(args.outputs / "confusion_matrix_overall.csv")
        for k, v in overall_m.items():
            session.add(ValidationMetric(region="overall", metric=k, value=round(v, 4)))

        print("\nOverall Validation Metrics:")
        for k, v in overall_m.items():
            print(f"  {k:20s}: {v:.4f}")
        print("\nConfusion Matrix (rows=true, cols=predicted):")
        print(overall_cm.to_string())

        # Per-region metrics
        for rname, grp in labelled.groupby("region"):
            rm, rcm = compute_metrics(grp)
            all_metrics[str(rname)] = rm
            confusion_matrices[str(rname)] = {
                "labels": rcm.index.tolist(),
                "matrix": rcm.values.tolist(),
            }
            rcm.to_csv(args.outputs / f"confusion_matrix_{rname}.csv")
            for k, v in rm.items():
                session.add(ValidationMetric(region=str(rname), metric=k, value=round(v, 4)))
            print(f"\nRegion '{rname}' (n={len(grp)}):")
            for k, v in rm.items():
                print(f"  {k:20s}: {v:.4f}")

        with open(args.outputs / "validation_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {"metrics": all_metrics, "confusion_matrices": confusion_matrices},
                f,
                indent=2,
            )

        session.commit()
        print(f"\nSaved validation metrics and samples to {args.db}.")
    finally:
        session.close()


if __name__ == "__main__":
    main()
