import os
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit
from sklearn.base import clone, is_classifier
from tabpfn import TabPFNClassifier, TabPFNRegressor

from selection import classification_weight, regression_weight


def fit_structure(data, train_ids, test_ids, z, y, head, device):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    morgan = data["morgan"]
    features = np.column_stack((morgan, data["autocorrelation"]))
    x = features[train_ids]
    classification = is_classifier(head)
    model_class = TabPFNClassifier if classification else TabPFNRegressor

    checkpoint = "auto"
    if directory := os.getenv("PHYSCHEM_TABPFN_DIR"):
        kind = "classifier" if classification else "regressor"
        checkpoint = Path(directory).expanduser() / f"tabpfn-v2-{kind}.ckpt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    def score(features, labels, queries):
        model = model_class(device=device, model_path=checkpoint, n_estimators=8, softmax_temperature=0.7,
                            random_state=0, n_jobs=1, ignore_pretraining_limits=True)
        model.fit(features, labels)
        if classification:
            p = np.asarray(model.predict_proba(queries)[:, 1], dtype=float)
            return logit(np.clip(p, 1e-6, 1 - 1e-6))
        return np.asarray(model.predict(queries), dtype=float)

    order = np.random.default_rng(0).permutation(len(y))
    folds = [order[i::3] for i in range(3)]
    structure, linear = np.empty(len(y)), np.empty(len(y))
    for held in folds:
        train = np.ones(len(y), dtype=bool)
        train[held] = False
        fold_head = clone(head).fit(z[train], y[train])
        if classification:
            labels = y[train]
            linear[held] = fold_head.decision_function(z[held])
        else:
            labels = y[train] - fold_head.predict(z[train])
            linear[held] = fold_head.predict(z[held])
        structure[held] = score(x[train], labels, x[held])

    if classification:
        weight = classification_weight(
            y, structure, linear, data["smiles"][train_ids], morgan[train_ids], z, folds
        )
        labels = y
    else:
        weight = regression_weight(data["y"][train_ids], structure, linear)
        labels = y - head.predict(z)
    return score(x, labels, features[test_ids]), weight
