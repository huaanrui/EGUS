"""Summarize five-seed factorial effects with crossed family/seed bootstrap."""

from pathlib import Path
import csv
import json

import numpy as np

from .constants import PANEL, MODELS, METHODS, SEEDS, RECORDED

MODEL_NAMES = dict(
    zip(
        MODELS,
        (
            "Qwen3-1.7B",
            "MiniCPM5-2B",
            "Qwen2.5-3B",
            "Qwen3-8B",
            "Qwen3.5-4B",
            "Qwen3.5-9B",
        ),
    )
)
CONFIGURATION_NAMES = dict(
    zip(
        METHODS,
        (
            "Original EGUS",
            "Contrast-based layer selection",
            "Data augmentation",
            "Both",
        ),
    )
)


def write_percent_summary(records, destination):
    """Readable accuracy and trigger-rate table (percent, not probabilities)."""
    table = []
    for r in records:
        row = {
            "model": MODEL_NAMES[r["model"]],
            "configuration": CONFIGURATION_NAMES[r["method"]],
            "layers": r["layers"],
        }
        row.update(
            {
                f"{key}_pct": round(value * 100, 6)
                for key, value in r.items()
                if key not in ("model", "method", "layers")
            }
        )
        row["overall_gate_before_pct"] = round(
            50 * (r["fresh_a_trigger"] + r["fresh_c_trigger"]), 6
        )
        row["overall_gate_after_pct"] = round(50 * (r["fresh_b_trigger"] + r["fresh_d_trigger"]), 6)
        row["accuracy_change_pp"] = round(
            100 * (r["fresh_perturbed_accuracy"] - r["fresh_original_accuracy"]), 6
        )
        table.append(row)
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap(diff, families, seed=20261125):
    groups = np.array([np.flatnonzero(families == f) for f in np.unique(families)])
    assert groups.ndim == 2  # exactly eight pairs per fresh family
    rng = np.random.default_rng(seed)
    g = rng.integers(len(groups), size=(4000, len(groups)))
    s = rng.integers(diff.shape[0], size=(4000, diff.shape[0]))
    pair_indices = groups[g].reshape(4000, -1)
    values = diff[s[:, :, None], pair_indices[:, None, :]].mean((1, 2))
    return {"difference": float(diff.mean()), "ci": np.quantile(values, [0.025, 0.975]).tolist()}


def contrast_arrays(model, pairs, source):
    predictions = np.load(source / model / "predictions.npz")
    lookup = {uid: i for i, uid in enumerate(predictions["fresh_uids"])}
    a, b, c, d = [np.array([lookup[p[k]] for p in pairs]) for k in "abcd"]
    labels = predictions["fresh_labels"]
    families = np.array([p["family"] for p in pairs])
    scores = {}
    mechanism = {}
    for method in METHODS:
        mask = np.array([predictions[f"{s}_{method}_fresh_mask"] for s in SEEDS])
        pred = np.array([predictions[f"{s}_{method}_fresh_prediction"] for s in SEEDS])
        good = pred == labels
        scores[method] = {
            "pair_success_bc": (mask[:, b] & ~mask[:, c]).astype(float),
            "pair_success_bd": (mask[:, b] & ~mask[:, d]).astype(float),
            "b_trigger": mask[:, b].astype(float),
            "perturbed_accuracy": (good[:, b].astype(float) + good[:, d].astype(float)) / 2,
            "original_accuracy": (good[:, a].astype(float) + good[:, c].astype(float)) / 2,
        }
        q = np.array([predictions[f"{s}_{method}_question_mask"] for s in SEEDS]).reshape(5, -1, 4)
        p = np.array([predictions[f"{s}_{method}_question_score"] for s in SEEDS]).reshape(5, -1, 4)
        # Order per scene is (fact0,q0), (fact0,q1), (fact1,q0), (fact1,q1).
        mechanism[method] = {
            "both_contexts_correct": float(
                (~q[:, :, 0] & q[:, :, 1] & q[:, :, 2] & ~q[:, :, 3]).mean()
            ),
            "both_rankings_correct": float(
                ((p[:, :, 1] > p[:, :, 0]) & (p[:, :, 2] > p[:, :, 3])).mean()
            ),
        }
    comparisons = {}
    for first, second in (
        ("original_contrast", "original_original"),
        ("augmented_original", "original_original"),
        ("augmented_contrast", "original_contrast"),
        ("augmented_contrast", "augmented_original"),
        ("augmented_contrast", "original_original"),
    ):
        comparisons[f"{first}_minus_{second}"] = {
            metric: bootstrap(scores[first][metric] - scores[second][metric], families)
            for metric in scores[first]
        }
    return comparisons, mechanism


def summarize(source=RECORDED, output=None, models=MODELS):
    source = Path(source)
    output = Path(output) if output is not None else source
    output.mkdir(parents=True, exist_ok=True)
    records = []
    summary = {}
    pairs = read(PANEL / "fresh_pairs.json")
    for name in models:
        path = source / name / "results.json"
        if not path.exists():
            raise FileNotFoundError(path)
        result = read(path)
        comparisons, mechanism = contrast_arrays(name, pairs, source)
        summary[name] = {"base": result["base"], "comparisons": comparisons}
        for method in METHODS:
            vals = [s[method] for s in result["seeds"].values()]
            rec = {
                "model": name,
                "method": method,
                "layers": ",".join(str(s["layer"]) for s in vals),
            }
            for field in ("paper_test", "fresh", "question"):
                for k in vals[0][field]:
                    rec[f"{field}_{k}"] = float(np.mean([v[field][k] for v in vals]))
            rec.update({f"question_{k}": v for k, v in mechanism[method].items()})
            records.append(rec)
    if not records:
        return
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(
        json.dumps({"records": records, "models": summary}, indent=2), encoding="utf-8"
    )
    write_percent_summary(records, output / "six_models_summary.csv")
    for r in records:
        print(
            r["model"],
            r["method"],
            r["layers"],
            *[
                f"{r[k] * 100:.2f}"
                for k in (
                    "paper_test_accuracy",
                    "fresh_original_accuracy",
                    "fresh_perturbed_accuracy",
                    "fresh_a_trigger",
                    "fresh_b_trigger",
                    "fresh_c_trigger",
                    "fresh_d_trigger",
                    "fresh_pair_success_bc",
                    "fresh_pair_success_bd",
                    "fresh_auc_bc",
                    "question_ambig_trigger",
                    "question_sufficient_trigger",
                    "question_context_pair_success",
                    "question_context_pair_rank",
                    "question_both_contexts_correct",
                    "question_auroc",
                )
            ],
        )

    return records
