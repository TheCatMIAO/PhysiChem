"""Evaluate molecular predictions or export a training split."""

import argparse
import csv
import io
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score, root_mean_squared_error

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
REGRESSION = ("freesolv", "ppbr", "caco2")
ENDPOINTS = (*REGRESSION, "bbb", "pampa", "pgp")


def test_records(endpoint):
    with np.load(DATA / f"{endpoint}.npz") as data:
        test = data["test"]
        return data["record_id"][test], data["y"][test]


def read_split(endpoint, fit, archive=None):
    with np.load(DATA / f"{endpoint}.npz") as data:
        indices = {part: data[part][fit - 1] for part in ("train", "valid")}
        indices["test"] = data["test"]
        ids = data["record_id"]
        order = np.concatenate(list(indices.values()))
        np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))
        if archive is None:
            arrays = {
                "x": np.column_stack((data["morgan"], data["autocorrelation"])),
                "phi": data["phi"], "y_raw": data["y"], "smiles": data["smiles"], "record_id": ids,
            }
            return {f"{part}__{k}": v[idx] for part, idx in indices.items() for k, v in arrays.items()}

    filename = f"{endpoint}__{fit}.npz"
    matches = [name for name in archive.namelist() if Path(name).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected one copy of {filename} in the data archive")
    with np.load(io.BytesIO(archive.read(matches[0]))) as split:
        for part, idx in indices.items():
            np.testing.assert_array_equal(split[part + "__record_id"], ids[idx])
        return dict(split)


def check_endpoint(ref, endpoint, archive):
    key = endpoint + "__"
    pred = ref[key + "y_pred"]
    score = ref[key + "baseline"] + ref[key + "contributions"].sum(axis=-1)
    regression = endpoint in REGRESSION
    reconstructed = score if regression else expit(score)
    np.testing.assert_allclose(reconstructed, pred, atol=1e-12, rtol=0)
    metrics = []
    _, y = test_records(endpoint)
    for fit, p in enumerate(pred, 1):
        if archive is not None:
            np.testing.assert_array_equal(read_split(endpoint, fit, archive)["test__y_raw"], y)
        if regression:
            actual = [root_mean_squared_error(y, p), r2_score(y, p)]
        else:
            actual = [roc_auc_score(y, p), average_precision_score(y, p)]
        metrics.append(actual)
    names = ("RMSE", "R²") if regression else ("ROC-AUC", "AP")
    values = [f"{name} {col.mean():.4f} ± {col.std():.4f}" for name, col in zip(names, np.asarray(metrics).T)]
    print(f"{endpoint:9}  {values[0]:26} {values[1]}")


def check_pairs(ref):
    """Take B minus A within each pair and average each metric over five runs."""
    ids, y = test_records("freesolv")
    index = {record: i for i, record in enumerate(ids)}
    with (HERE / "pairs.csv").open(newline="") as handle:
        pairs = [(index[row["a_id"]], index[row["b_id"]]) for row in csv.DictReader(handle)]
    if len(pairs) != 855 or len({tuple(sorted(p)) for p in pairs}) != 855:
        raise ValueError("Expected 855 distinct FreeSolv pairs")
    a, b = np.array(pairs).T
    measured = y[b] - y[a]
    nonzero = np.abs(measured) > 1e-12
    members = np.concatenate((a, b))
    counts = np.bincount(members, minlength=len(y))
    used = counts > 0
    print(f"\nFreeSolv   {len(pairs)} pairs, {used.sum()} molecules, MAE in kcal/mol")
    print("Component      Pair MAE   Molecule MAE   Pearson r   Direction")
    components = {
        "Descriptors": ref["freesolv__contributions"].sum(axis=-1),
        "Baseline": ref["freesolv__baseline"],
        "PhysiChem": ref["freesolv__y_pred"],
    }
    for name, values in components.items():
        results = []
        for p in values:
            delta = p[b] - p[a]
            error = np.abs(delta - measured)
            sums = np.bincount(members, weights=np.tile(error, 2), minlength=len(y))
            molecule_mae = (sums[used] / counts[used]).mean()
            r = np.corrcoef(measured, delta)[0, 1]
            direction = (np.sign(delta[nonzero]) == np.sign(measured[nonzero])).mean()
            results.append([error.mean(), molecule_mae, r, direction])
        mae, mol, r, direction = np.mean(results, axis=0)
        print(f"{name:13} {mae:9.4f} {mol:14.4f} {r:11.4f} {direction:11.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="ZIP file containing data splits")
    parser.add_argument("--export", choices=ENDPOINTS, help="Save a split in data/")
    parser.add_argument("--fit", type=int, choices=range(1, 6), help="Split number for --export (default 1)")
    args = parser.parse_args()
    if args.fit and not args.export:
        parser.error("--fit requires --export")

    bundle = ZipFile(args.archive) if args.archive else nullcontext()
    with bundle as archive:
        if args.export:
            fit = args.fit or 1
            data = read_split(args.export, fit, archive)
            dest = Path("data") / f"{args.export}__{fit}.npz"
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                parser.error(f"{dest} already exists. Reuse this file as the input to train.py.")
            with dest.open("xb") as out:
                np.savez_compressed(out, **data)
            print(f"Saved {dest}")
            return

        with np.load(HERE / "reference.npz") as ref:
            for endpoint in ENDPOINTS:
                check_endpoint(ref, endpoint, archive)
            ids, _ = test_records("pampa")
            i, = np.flatnonzero(ids == "pampa:26")
            p = expit(ref["pampa__baseline"][0, i])
            print(f"PAMPA 26, run 1   baseline {p:.2%}   prediction {ref['pampa__y_pred'][0, i]:.2%}")
            check_pairs(ref)


if __name__ == "__main__":
    main()
