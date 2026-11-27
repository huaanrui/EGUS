"""Extend the original 352-question diagnostic without changing its panel."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from egus.io import read, rows, sha, write
from egus.policies import select_threshold
from .constants import MODELS, SEEDS
from .followup import EN, OLD, PILOT, get_features, frozen_gate
from . import diagnostic_data as pilot
from .protocol import labels
from .runner import setup_engine


def run(model, models_root, output, cache):
    pilot.prepare()
    output.mkdir(parents=True, exist_ok=True)
    write(
        output / "plan_frozen.json",
        {
            "model": model,
            "script": sha(Path(__file__)),
            "panel": sha(PILOT / "pairs.json"),
            "source": sha(OLD / model / "selections_frozen.json"),
        },
    )
    test = rows(EN / "test.jsonl")
    new = rows(PILOT / "new_test.jsonl")
    pairs = read(PILOT / "pairs.json")
    val = rows(EN / "validation.jsonl")
    all_rows = test + new
    y, u, ins = labels(all_rows)
    index = {r["uid"]: i for i, r in enumerate(all_rows)}
    engine, _ = setup_engine(model, output, models_root)
    try:
        features, scores = get_features(engine, "original_test", test, cache)
        nfeat, nscores = get_features(engine, "pilot_new", new)
        base = np.concatenate([scores, nscores]).argmax(1)
        arrays = {
            "uids": np.array([r["uid"] for r in all_rows]),
            "base": base,
            "labels": y,
            "unknown": u,
        }
        surf, lengths = pilot.surface_features(engine.tokenizer, all_rows)
        vx, _ = pilot.surface_features(engine.tokenizer, val)
        vv = labels(val)[2]
        report = {"model": model, "seeds": {}}
        for seed in SEEDS:
            train = rows(EN / f"train_{seed}.jsonl")
            tx, _ = pilot.surface_features(engine.tokenizer, train)
            ty = labels(train)[2].astype(int)
            methods = {}
            for name, cols in [("sentence", [0]), ("token", [1]), ("surface", list(range(10)))]:
                classifier = make_pipeline(
                    StandardScaler(), LogisticRegression(C=1, max_iter=10000, tol=1e-4)
                )
                classifier.fit(tx[:, cols], ty)
                tau = select_threshold(classifier.predict_proba(vx[:, cols])[:, 1], vv, 0.02)[0][
                    "threshold"
                ]
                methods[name] = (classifier.predict_proba(surf[:, cols])[:, 1], tau)
            layer, w, b, t = frozen_gate(OLD, model, seed, "original_original")
            signal = expit(
                np.concatenate(
                    [np.asarray(features[layer], float), np.asarray(nfeat[layer], float)]
                )
                @ w
                + b
            )
            methods["egus"] = (signal, t)
            result = {}
            for name, (score, tau) in methods.items():
                mask = score > tau
                pred = np.where(mask, u, base)
                n = len(test)
                result[name] = {
                    "original": pilot.summarize_original(
                        ins[:n], y[:n], base[:n], pred[:n], mask[:n], score[:n]
                    ),
                    "all": pilot.summarize_pairs(index, pairs, y, base, pred, mask, score, lengths),
                    "one_sentence_token_close": pilot.summarize_pairs(
                        index,
                        pairs,
                        y,
                        base,
                        pred,
                        mask,
                        score,
                        lengths,
                        lambda c: (
                            c["evidence_sentences"] == 1
                            and abs(lengths[index[c["b"]]] - lengths[index[c["c"]]]) <= 5
                        ),
                    ),
                }
                arrays.update(
                    {
                        f"{seed}_{name}_scores": score,
                        f"{seed}_{name}_trigger": mask,
                        f"{seed}_{name}_pred": pred,
                    }
                )
            report["seeds"][str(seed)] = {"methods": result}
        np.savez_compressed(output / "predictions.npz", **arrays)
        write(output / "results.json", report)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--models-root", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cached", type=Path)
    a = parser.parse_args()
    with threadpool_limits(limits=4):
        run(a.model, a.models_root, a.output, a.cached)
