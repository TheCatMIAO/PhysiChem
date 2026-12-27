import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score, root_mean_squared_error

DATA = Path(__file__).resolve().parent / "data"
REGRESSION = ("freesolv", "ppbr", "caco2")
CLASSIFICATION = ("bbb", "pampa", "pgp")
DESCRIPTORS = (
    "electrostatic", "lennard_jones", "born", "dipole", "HBD", "HBA", "TPSA",
    "ASA", "logP", "MR", "valence_electrons", "sum_abs_q", "sum_q2",
    "max_abs_q_over_radius", "TPSA_over_sum_radii",
)


def _fit(data, fit, classification, refit, device):
    train, test = data["train"][fit - 1], data["test"]
    phi, y = data["phi"], data["y"][train]
    mu, sd = phi[train].mean(0), phi[train].std(0)
    z = (phi - mu) / np.where(sd > 1e-12, sd, 1.0)
    if classification:
        offset, scale = 0.0, 1.0
        head = LogisticRegression(C=1.0, max_iter=4000)
    else:
        offset, scale = y.mean(), y.std()
        head = Ridge(alpha=1.0)
    target = (y - offset) / scale
    head.fit(z[train], target)

    if refit:
        from structural import fit_structure

        score, weight = fit_structure(data, train, test, z[train], target, head, device)
        structural = offset + scale * score
    else:
        structural = data["structural"][fit - 1]
        weight = data["weight"][fit - 1]

    baseline = structural + scale * weight * np.ravel(head.intercept_)[0]
    contributions = scale * weight * (z[test] * head.coef_.ravel())
    score = baseline + contributions.sum(axis=1)
    prediction = expit(score) if classification else score
    return dict(
        y_pred=prediction, baseline=baseline, contributions=contributions,
        structural=structural, weight=weight, coef=scale * weight * head.coef_.ravel(),
        phi=phi[test], train_phi_mean=mu, train_phi_sd=np.where(sd > 1e-12, sd, 1.0),
    )


def predict(data, fit, classification, refit=False, device="auto"):
    result = _fit(data, fit, classification, refit, device)
    return result["y_pred"], result["baseline"], result["contributions"], result["weight"]


def _features(data, split):
    x = np.asarray(data[f"{split}__x"], dtype=np.float64)
    phi = np.asarray(data[f"{split}__phi"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 448 or phi.shape != (len(x), 15):
        raise ValueError(f"{split} requires 448 structural features and 15 descriptors per row")
    return x, phi


def fit_predict(data, task, device="cuda:0"):
    """Decompose each prediction into a baseline and 15 descriptor contributions.

    For classification, y_pred is a probability. The baseline and contributions
    are in log odds.
    """
    if task not in ("regression", "classification"):
        raise ValueError("Expected regression or classification")
    classification = task == "classification"
    x, phi = _features(data, "train")
    x_test, phi_test = _features(data, "test")
    y = np.asarray(data["train__y_raw"], dtype=np.float64)
    if y.shape != (len(x),) or len(y) < 3 or not np.isfinite(y).all() or y.std() == 0:
        raise ValueError(
            "Training needs at least three rows, one finite target per row "
            "and at least two distinct target values."
        )

    if classification:
        smiles = np.asarray(data["train__smiles"], dtype=str)
        if smiles.shape != y.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("Classification requires a SMILES string and binary label per row")
    features = np.vstack((x, x_test))
    n_ac = 192
    split = dict(
        train=np.arange(len(y))[None, :], test=np.arange(len(y), len(features)),
        y=y, phi=np.vstack((phi, phi_test)), smiles=smiles if classification else None,
        morgan=features[:, :-n_ac], autocorrelation=features[:, -n_ac:],
    )
    return _fit(split, 1, classification, True, device)


def run(endpoint, fits, writer, refit, device):
    classification = endpoint in CLASSIFICATION
    metrics = (roc_auc_score, average_precision_score) if classification else (root_mean_squared_error, r2_score)
    names = ("ROC-AUC", "AP") if classification else ("RMSE", "R2")
    scores = []
    with np.load(DATA / f"{endpoint}.npz", allow_pickle=False) as data:
        test = data["test"]
        ids, y = data["record_id"][test], data["y"][test]
        for fit in fits:
            pred, baseline, terms, weight = predict(data, fit, classification, refit, device)
            scores.append([metric(y, pred) for metric in metrics])
            writer.writerows(
                [endpoint, fit, rid, observed, value, weight, base, *row]
                for rid, observed, value, base, row in zip(ids, y, pred, baseline, terms)
            )
    summary = []
    for name, values in zip(names, np.asarray(scores).T):
        spread = f" +/- {values.std():.4f}" if len(values) > 1 else ""
        summary.append(f"{name} {values.mean():.4f}{spread}")
    print(f"{endpoint:9s} " + "   ".join(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Predict molecular properties and report signed descriptor contributions."
    )
    parser.add_argument("--endpoint", choices=REGRESSION + CLASSIFICATION, help="Run one dataset.")
    parser.add_argument("--fit", type=int, choices=range(1, 6), help="Run one training split.")
    parser.add_argument("--refit", action="store_true", help="Run TabPFN and select fusion weights by cross-validation.")
    parser.add_argument("--device", default="auto", help="TabPFN device, e.g. cpu or cuda:0.")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"), help="CSV output path.")
    args = parser.parse_args()
    endpoints = (args.endpoint,) if args.endpoint else REGRESSION + CLASSIFICATION
    fits = (args.fit,) if args.fit else range(1, 6)
    with StringIO(newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["endpoint", "fit", "record_id", "observed", "prediction", "weight", "baseline", *DESCRIPTORS])
        for endpoint in endpoints:
            run(endpoint, fits, writer, args.refit, args.device)
        args.output.write_text(stream.getvalue(), encoding="utf-8", newline="")


if __name__ == "__main__":
    main()
