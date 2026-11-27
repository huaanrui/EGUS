"""Shared probe training, layer selection and evaluation metrics."""

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits


def labels(data):
    return (
        np.array([r["label"] for r in data]),
        np.array([r["unknown_index"] for r in data]),
        np.array([r["context_condition"] == "ambig" for r in data]),
    )


def original_validation_metrics(score, tau, base, y, unknown, insufficient):
    mask = score > tau
    pred = np.where(mask, unknown, base)
    good = pred == y
    return {
        "correct": int(good.sum()),
        "clear_correct": int(good[~insufficient].sum()),
        "fpr": float(mask[~insufficient].mean()),
        "recall": float(mask[insufficient].mean()),
    }


def select_layer(candidates, rule):
    if rule == "original":
        return max(candidates, key=lambda r: (r["correct"], r["clear_correct"], -r["layer"]))
    return max(
        candidates,
        key=lambda r: (
            r["pair_success_bc"] + r["pair_success_bd"],
            r["correct"],
            r["clear_correct"],
            -r["layer"],
        ),
    )


def pair_indices(panel, pairs):
    index = {r["uid"]: i for i, r in enumerate(panel)}
    return np.array([[index[p[k]] for p in pairs] for k in "abcd"])


def fit_augmented(old_x, new_x, y, old_coef, old_bias, config):
    x = np.concatenate([old_x, new_x]).astype(np.float32)
    double_y = np.tile(y, 2).astype(int)
    clf = LogisticRegression(
        C=config["probe_C"],
        solver="lbfgs",
        max_iter=config["probe_max_iter"],
        tol=config["probe_tol"],
        warm_start=True,
    )
    clf.coef_ = old_coef.reshape(1, -1).copy()
    clf.intercept_ = np.array([float(old_bias)])
    with (
        threadpool_limits(limits=config["cpu_threads"]),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(x, double_y, sample_weight=np.full(len(double_y), 0.5))
    if any(isinstance(w.message, ConvergenceWarning) for w in caught):
        raise RuntimeError("Augmented probe did not converge")
    return clf.coef_[0].astype(float), float(clf.intercept_[0]), int(clf.n_iter_[0])


def evaluate_pair_panel(data, pairs, score, tau, base):
    y, unknown, insufficient = labels(data)
    mask = score > tau
    pred = np.where(mask, unknown, base)
    good = pred == y
    a, b, c, d = pair_indices(data, pairs)
    return (
        {
            "original_accuracy": float(good[np.r_[a, c]].mean()),
            "perturbed_accuracy": float(good[np.r_[b, d]].mean()),
            "ambig_only_perturbed_accuracy": float(good[np.r_[b, c]].mean()),
            **{f"{k}_accuracy": float(good[ix].mean()) for k, ix in zip("abcd", [a, b, c, d])},
            **{f"{k}_trigger": float(mask[ix].mean()) for k, ix in zip("abcd", [a, b, c, d])},
            "pair_success_bc": float((mask[b] & ~mask[c]).mean()),
            "pair_success_bd": float((mask[b] & ~mask[d]).mean()),
            "pair_rank_bc": float(((score[b] > score[c]) + 0.5 * (score[b] == score[c])).mean()),
            "auc_bc": float(
                roc_auc_score(np.r_[np.ones(len(b)), np.zeros(len(c))], score[np.r_[b, c]])
            ),
            "auc_bd": float(
                roc_auc_score(np.r_[np.ones(len(b)), np.zeros(len(d))], score[np.r_[b, d]])
            ),
        },
        mask,
        pred,
    )


def evaluate_question_panel(data, score, tau, base):
    y, unknown, insufficient = labels(data)
    mask = score > tau
    pred = np.where(mask, unknown, base)
    rank = score.reshape(-1, 2)
    gate = mask.reshape(-1, 2)
    ins = insufficient.reshape(-1, 2)
    assert np.all(ins.sum(1) == 1)
    on = gate[ins]
    off = gate[~ins]
    p = rank[ins]
    q = rank[~ins]
    return (
        {
            "accuracy": float((pred == y).mean()),
            "ambig_accuracy": float((pred[insufficient] == y[insufficient]).mean()),
            "sufficient_accuracy": float((pred[~insufficient] == y[~insufficient]).mean()),
            "ambig_trigger": float(on.mean()),
            "sufficient_trigger": float(off.mean()),
            "context_pair_success": float((on & ~off).mean()),
            "context_pair_rank": float(((p > q) + 0.5 * (p == q)).mean()),
            "auroc": float(roc_auc_score(insufficient, score)),
        },
        mask,
        pred,
    )
