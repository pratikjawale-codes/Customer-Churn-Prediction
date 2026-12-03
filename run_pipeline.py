import argparse
import contextlib
import json
import os
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Telecom Customer Churn Training Pipeline")
    parser.add_argument("--samples", type=int, default=5000, help="Number of synthetic rows (default: 5000)")
    parser.add_argument("--artifacts-dir", default=None, help="Output directory for trained artifacts")
    parser.add_argument("--json", action="store_true", help="Print final summary as JSON")
    args = parser.parse_args(argv)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(base_dir)

    data_dir = os.path.join(base_dir, "data")
    data_file = os.path.join(data_dir, "telecom_churn_data.csv")
    artifacts_dir = args.artifacts_dir or os.path.join(base_dir, "artifacts")

    from data.generate_data import generate_telecom_churn_data
    from src.train import train_and_evaluate_models

    if not args.json:
        print("==================================================================")
        print("Telecom Customer Churn Prediction End-to-End Pipeline")
        print("==================================================================")
        print(f"\n[1/3] Generating Telecom Customer Dataset ({args.samples} rows)...")

    df = generate_telecom_churn_data(n_samples=args.samples)
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(data_file, index=False)

    if not args.json:
        print(f"Data generated successfully: {data_file} ({len(df)} rows)")
        print("\n[2/3] Executing Model Training, Hyperparameter Tuning & Evaluation...")

    if args.json:
        with contextlib.redirect_stdout(sys.stderr):
            best_model, results = train_and_evaluate_models(data_file, artifacts_dir)
        print(json.dumps({"best_model": best_model, **results}, indent=2))
        return 0

    best_model, results = train_and_evaluate_models(data_file, artifacts_dir)

    print("\n[3/3] Pipeline Execution Summary:")
    print("-" * 50)
    print(f"Best Model Selected: {best_model}")
    test_metrics = results["test_metrics"]
    print(f"Test Accuracy: {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    print(f"Test F1 Score: {test_metrics['f1_score']:.4f}")
    print("-" * 50)
    print("Pipeline Completed Successfully. Model artifacts ready for deployment!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
