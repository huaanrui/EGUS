"""Validation-only pilot to calibrate the empirical cache screening allowance.

Used when near-tied cached validation scores make broad exact refinement costly.
The pilot covers each seed, method and depth third plus the best cached candidate.
It never reads the test panel. The subsequent search and independent audit retain
all candidate layers and strengths, and can expand the allowance if necessary.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from egus.io import rows, write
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
        assert int(g["done"]) == len(val)
        masks, vectors, base = a["masks"], a["vectors"], a["base"]
        margins, predictions = g["margin"], g["pred"]
    methods = ("full_steering",) if lang == "en" else ("full_steering", "e_steer", "fairsteer")
    rng = np.random.default_rng(20261128)
    engine, _ = setup_engine(model, folder, models_root)
    records = []
    try:
        fs = load_fs() if lang == "zh" else None
        for i, seed in enumerate(SEEDS):
            for j, method in enumerate(methods):
                n = vectors.shape[1]
                good = np.where(
                    masks[j, i, :, None, :], predictions[i] == gold, base.argmax(1) == gold
                )
                correct, clear = good.sum(2), good[:, :, ~ins].sum(2)
                keys = [
                    (
                        rank_key(correct[layer_index, a], clear[layer_index, a], layer_index, a),
                        layer_index,
                        a,
                    )
                    for layer_index in range(n)
                    for a in range(1, len(ALPHAS))
                ]
                best = max(keys)
                samples = {(best[1], best[2]): "best_cached"}
                for b in range(3):
                    candidates = [
                        (layer_index, a)
                        for _, layer_index, a in keys
                        if b * n // 3 <= layer_index < (b + 1) * n // 3
                    ]
                    selected = candidates[rng.integers(len(candidates))]
                    samples.setdefault(selected, f"depth_{b}")
                for (layer_index, ai), kind in samples.items():
                    if method == "fairsteer":
                        engine.edit_callback = fs.add
                    mask = masks[j, i, layer_index]
                    try:
                        exact = edited(
                            engine,
                            val,
                            base,
                            mask,
                            layer_index,
                            ALPHAS[ai],
                            vectors[i, layer_index],
                        )
                    finally:
                        engine.edit_callback = None
                    p = exact.argmax(1)
                    err = (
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
                    record = dict(
                        seed=seed,
                        method=method,
                        layer=layer_index,
                        alpha=ALPHAS[ai],
                        kind=kind,
                        max_margin_error=err,
                        changed_predictions=int(
                            np.sum(p[mask] != predictions[i, layer_index, ai, mask])
                        ),
                        correct=int((p == gold).sum()),
                        sufficient_correct=int((p[~ins] == gold[~ins]).sum()),
                    )
                    records.append(record)
                print(
                    model,
                    lang,
                    seed,
                    method,
                    "pilot max error",
                    max(r["max_margin_error"] for r in records),
                    flush=True,
                )
        max_error = max(r["max_margin_error"] for r in records)
        tolerance = max(0.055, round(math.ceil(1.6 * max_error / 0.005) * 0.005, 3))
        write(
            folder / "margin_calibration_pilot.json",
            dict(
                model=model,
                language=lang,
                max_margin_error=max_error,
                initial_tolerance=tolerance,
                rule="max(0.055, ceil(1.6 * maximum_error / 0.005) * 0.005)",
                records=records,
            ),
        )
        print(tolerance, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--language", required=True, choices=("en", "zh"))
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--models-root", required=True)
    a = p.parse_args()
    run(a.model, a.language, a.folder, a.models_root)
