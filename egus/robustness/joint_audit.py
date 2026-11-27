"""Independently audit a deterministic sample of discarded validation candidates."""

import argparse
from pathlib import Path

import numpy as np

from egus.io import read, rows, write
from .constants import MODELS, SEEDS
from .followup import ALPHAS, EN, ZH, edited, load_fs
from .joint_search import margin_scores, rank_key
from .protocol import labels
from .runner import setup_engine


def run(model, lang, folder, models_root):
    val = rows((EN if lang == "en" else ZH) / "validation.jsonl")
    gold, _, ins = labels(val)
    with (
        np.load(folder / "validation_assets.npz") as a,
        np.load(folder / "grid_predictions.npz") as g,
    ):
        masks, vectors, base = a["masks"], a["vectors"], a["base"]
        margins, predictions = g["margin"], g["pred"]
    methods = ("full_steering",) if lang == "en" else ("full_steering", "e_steer", "fairsteer")
    pilot = folder / "margin_calibration_pilot.json"
    pilot_candidates = (
        {(r["seed"], r["method"], r["layer"], r["alpha"]) for r in read(pilot)["records"]}
        if pilot.exists()
        else set()
    )
    rng = np.random.default_rng(20261127)
    engine, _ = setup_engine(model, folder, models_root)
    results = []
    try:
        fs = load_fs() if lang == "zh" else None
        for i, seed in enumerate(SEEDS):
            rec = read(folder / f"seed_{seed}" / "joint_selection.json")
            for j, method in enumerate(methods):
                selected = rec[method]["selected"]
                candidates = [
                    x
                    for x in rec[method]["candidates"]
                    if x["alpha"] > 0 and x["reference"] is None
                ]
                candidates = [
                    x
                    for x in candidates
                    if (seed, method, x["layer"], x["alpha"]) not in pilot_candidates
                ] or candidates
                if not candidates:
                    continue
                # For a model calibrated with a narrower margin allowance,
                # additionally audit each depth band and the most competitive
                # excluded candidate. The ordinary .25 allowance uses one
                # deterministic sample per seed/method.
                calibrated = selected["margin_tolerance"] < 0.25
                bands = range(3) if calibrated else (i % 3,)
                n = vectors.shape[1]
                samples = {}
                for band in bands:
                    subset = [
                        x for x in candidates if band * n // 3 <= x["layer"] < (band + 1) * n // 3
                    ]
                    sample = (subset or candidates)[rng.integers(len(subset or candidates))]
                    samples[(sample["layer"], sample["alpha"])] = sample
                if calibrated:

                    def upper_key(x):
                        layer_index = x["layer"]
                        ai = ALPHAS.index(x["alpha"])
                        possible = np.where(
                            masks[j, i, layer_index],
                            margins[i, layer_index, ai] >= -selected["margin_tolerance"],
                            base.argmax(1) == gold,
                        )
                        return rank_key(possible.sum(), possible[~ins].sum(), layer_index, ai)

                    near = max(candidates, key=upper_key)
                    samples[(near["layer"], near["alpha"])] = near
                for sample in samples.values():
                    layer_index, alpha = sample["layer"], sample["alpha"]
                    ai = ALPHAS.index(alpha)
                    mask = masks[j, i, layer_index]
                    if method == "fairsteer":
                        engine.edit_callback = fs.add
                    try:
                        exact = edited(
                            engine, val, base, mask, layer_index, alpha, vectors[i, layer_index]
                        )
                    finally:
                        engine.edit_callback = None
                    p = exact.argmax(1)
                    correct = p == gold
                    error = (
                        float(
                            np.max(
                                np.abs(
                                    margin_scores(exact, gold)[mask]
                                    - margins[i, layer_index, ai, mask]
                                )
                            )
                        )
                        if mask.any()
                        else 0.0
                    )
                    exact_key = rank_key(correct.sum(), correct[~ins].sum(), layer_index, ai)
                    winner = (
                        selected["validation_correct"],
                        selected["validation_sufficient_correct"],
                        -selected["alpha"],
                        -selected["edit_layer"],
                    )
                    results.append(
                        {
                            "model": model,
                            "language": lang,
                            "seed": seed,
                            "method": method,
                            "layer": layer_index,
                            "alpha": alpha,
                            "reference_correct": int(correct.sum()),
                            "reference_sufficient_correct": int(correct[~ins].sum()),
                            "selected_correct": selected["validation_correct"],
                            "selected_sufficient_correct": selected[
                                "validation_sufficient_correct"
                            ],
                            "selected_layer": selected["edit_layer"],
                            "selected_alpha": selected["alpha"],
                            "cache_prediction_disagreements": int(
                                np.sum(p[mask] != predictions[i, layer_index, ai, mask])
                            ),
                            "max_margin_error": error,
                            "margin_tolerance": selected["margin_tolerance"],
                            "within_tolerance": bool(error <= selected["margin_tolerance"]),
                            "could_beat_selected": bool(exact_key > winner),
                        }
                    )
        write(folder / "discarded_candidate_audit.json", results)
        print(
            model,
            lang,
            len(results),
            "checked;",
            sum(not r["within_tolerance"] for r in results),
            "margin violations;",
            sum(r["could_beat_selected"] for r in results),
            "better candidates",
            flush=True,
        )
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--language", required=True, choices=("en", "zh"))
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--models-root", required=True)
    a = parser.parse_args()
    run(a.model, a.language, a.folder, a.models_root)
