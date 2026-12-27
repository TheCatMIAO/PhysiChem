"""Select the fusion weight from out-of-fold predictions on the training set."""

import numpy as np
from rdkit import Chem
from scipy.special import expit, logit
from sklearn.metrics import mean_squared_error, roc_auc_score

WEIGHTS = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4)
AUC_TOLERANCE = 0.001


def regression_weight(y, structure, linear):
    def rmse(weight):
        pred = y.mean() + y.std() * (structure + weight * linear)
        return np.sqrt(mean_squared_error(y, pred))

    return min(WEIGHTS, key=rmse)


def _structure_key(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid training SMILES")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _group_mean(values, groups, counts):
    merged = np.zeros((len(counts), values.shape[1]))
    np.add.at(merged, groups, values)
    return merged / counts[:, None]


def _neighbors(bits):
    """Rank neighbors by Tanimoto similarity between Morgan fingerprints."""
    if len(bits) < 33:
        raise ValueError("Each classification fold needs at least 33 distinct structures")
    inter = bits @ bits.T
    sizes = bits.sum(axis=1)
    union = sizes[:, None] + sizes - inter
    similarity = np.divide(inter, union, out=np.ones_like(inter), where=union > 0)
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1, kind="stable")[:, :32]


def _local_r2(z, targets, neighbors):
    """Fit ridge regression on odd-ranked neighbors and score it on even-ranked neighbors."""
    fit_idx, eval_idx = neighbors[:, ::2], neighbors[:, 1::2]
    x, y = z[fit_idx], targets[fit_idx]
    mean_x, mean_y = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    x_centered, y_centered = x - mean_x, y - mean_y
    x_transpose = x_centered.transpose(0, 2, 1)
    gram = x_transpose @ x_centered + np.eye(z.shape[1])
    coef = np.linalg.solve(gram, x_transpose @ y_centered)
    fitted = (z[eval_idx] - mean_x) @ coef + mean_y

    held = targets[eval_idx]
    total = ((held - held.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    residual = ((held - fitted) ** 2).sum(axis=1)
    valid = (held.std(axis=1) > 1e-12) & np.isfinite(residual)
    shared = valid.all(axis=1)
    if not shared.any():
        raise ValueError("No molecule has a valid local R² for every candidate weight.")
    return 1 - residual[shared] / total[shared]


def classification_weight(y, structure, linear, smiles, bits, z, folds):
    """Keep weights within AUC_TOLERANCE of the best ROC-AUC.

    For each weight, take the median local R² in each fold, then average
    those medians across folds.
    """
    probabilities = expit(structure[:, None] + linear[:, None] * np.array(WEIGHTS))
    auc = [roc_auc_score(y, p) for p in probabilities.T]
    keys = np.array([_structure_key(s) for s in smiles])
    medians = []
    for idx in folds:
        _, first, inverse, counts = np.unique(
            keys[idx], return_index=True, return_inverse=True, return_counts=True
        )
        neighbors = _neighbors(bits[idx[first]])
        group_z = _group_mean(z[idx], inverse, counts)
        avg = _group_mean(probabilities[idx], inverse, counts)
        targets = logit(np.clip(avg, 1e-6, 1 - 1e-6))
        medians.append(np.median(_local_r2(group_z, targets, neighbors), axis=0))

    scores = np.mean(medians, axis=0)
    eligible = [j for j, score in enumerate(auc) if score >= max(auc) - AUC_TOLERANCE]
    best = max(eligible, key=lambda j: (scores[j], auc[j], -WEIGHTS[j]))
    return WEIGHTS[best]
