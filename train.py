"""Train PhysiChem and save predictions and descriptor contributions."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, root_mean_squared_error

from physichem import fit_predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="NPZ split with precomputed molecular features")
    parser.add_argument("--task", choices=("regression", "classification"), required=True)
    parser.add_argument("--device", default="auto", help="TabPFN device, e.g. cpu or cuda:0.")
    parser.add_argument("--output", type=Path, help="Prediction file (default outputs/<input stem>.npz)")
    args = parser.parse_args()
    output = args.output or Path("outputs") / f"{args.input.stem}.npz"
    if output.suffix != ".npz" or output.resolve() == args.input.resolve():
        parser.error("Choose a separate .npz file for the output")

    with np.load(args.input, allow_pickle=False) as data:
        result = fit_predict(data, args.task, args.device)
        if "test__record_id" in data:
            result["record_id"] = data["test__record_id"]
        if "test__y_raw" in data:
            result["y_true"] = data["test__y_raw"]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    print(f"Saved {len(result['y_pred'])} predictions to {output} (weight={result['weight']})")
    if "y_true" in result:
        y, pred = result["y_true"], result["y_pred"]
        if args.task == "regression":
            print(f"RMSE = {root_mean_squared_error(y, pred):.6f}")
        elif len(np.unique(y)) == 2:
            print(f"ROC-AUC = {roc_auc_score(y, pred):.6f}")


if __name__ == "__main__":
    main()
