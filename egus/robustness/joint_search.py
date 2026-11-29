"""Full layer/strength validation search for steering and fixed-gate actions.

All candidate layers and the original strength grid are evaluated. A causal
prefix cache accelerates the grid; full-prompt forwards resolve the candidates
that could win under an empirical logit-margin tolerance. Test scores for
the final configurations always use the original full-prompt path.
"""

import argparse
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from egus.config import ROOT
from egus.io import read, rows, write, sha
from .cached_search import PrefixBatch
from .constants import MODELS, SEEDS
from .followup import (
    ALPHAS,
    EN,
    EP,
    ZH,
    direction,
    edited,
    fair_label,
    frozen_gate,
    get_features,
    load_fs,
    mask_for,
    metrics,
    standard_choices,
    standard_reference,
)
from .protocol import labels
from .runner import setup_engine


def atomic_npz(path, **values):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **values)
    temp.replace(path)


def margin_scores(scores, gold):
    answer = scores[:, :3]
    other = answer.copy()
    other[np.arange(len(gold)), gold] = -np.inf
    return answer[np.arange(len(gold)), gold] - other.max(1)


def prepare(engine, model, lang, source, val, vx, vs, cached, out):
    """Freeze candidate gate masks, steering vectors and native classifiers."""
    prepared = out / "validation_assets.npz"
    n = len(engine.layers)
    methods = ["full_steering"] if lang == "en" else ["full_steering", "e_steer", "fairsteer"]
    if prepared.exists():
        with np.load(prepared) as z:
            np.testing.assert_array_equal(z["val_uids"], [r["uid"] for r in val])
            np.testing.assert_array_equal(z["base"], vs)
            return methods, z["vectors"], z["masks"]
    vectors = []
    masks = np.zeros((len(methods), len(SEEDS), n, len(val)), dtype=bool)
    fs = load_fs() if lang == "zh" else None
    for i, seed in enumerate(SEEDS):
        train = rows((EN if lang == "en" else ZH) / f"train_{seed}.jsonl")
        vectors.append(direction(engine, train, seed, lang))
        layer, w, b, tau = frozen_gate(source, model, seed, "augmented_contrast")
        masks[0, i] = mask_for(vx, layer, w, b, tau)
        if lang == "zh":
            tx, ts = get_features(engine, f"train_{seed}", train, cached)
            ty = np.array([fair_label(r, int(p), lang) for r, p in zip(train, ts.argmax(1))])
            vy = np.array([fair_label(r, int(p), lang) for r, p in zip(val, vs.argmax(1))])
            from egus.baselines.author import numpy as to_numpy

            folder = out / f"seed_{seed}"
            folder.mkdir(exist_ok=True)
            candidates = read(source / model / f"seed_{seed}" / "candidates.json")["original"]
            for layer_index in range(n):
                with np.load(
                    source / model / f"seed_{seed}" / f"original_layer_{layer_index:02d}.npz"
                ) as z:
                    w, b = z["coef"], z["bias"]
                tau = candidates[layer_index]["tau"]
                assert candidates[layer_index]["layer"] == layer_index
                masks[1, i, layer_index] = mask_for(vx, layer_index, w, b, tau)
                classifier, _ = fs.fit(
                    seed,
                    np.asarray(tx[layer_index], np.float32),
                    ty,
                    np.asarray(vx[layer_index], np.float32),
                    vy,
                )
                masks[2, i, layer_index] = (
                    to_numpy(classifier.predict(np.asarray(vx[layer_index], np.float32))).reshape(
                        -1
                    )
                    == 0
                )
                joblib.dump(classifier, folder / f"fair_layer_{layer_index:02d}.joblib", compress=3)
            del tx, ts
        engine.log("joint_gates_prepared", language=lang, seed=seed)
    vectors = np.stack(vectors)
    atomic_npz(
        prepared, vectors=vectors, masks=masks, val_uids=np.array([r["uid"] for r in val]), base=vs
    )
    return methods, vectors, masks


def grid_search(engine, val, vx, vs, vectors, masks, out, block_limit):
    """Share each edited prompt across the three Chinese policies."""
    y, _, _ = labels(val)
    nseed, nlayer = vectors.shape[:2]
    shape = (nseed, nlayer, len(ALPHAS), len(val))
    path = out / "grid_predictions.npz"
    if path.exists():
        with np.load(path) as z:
            pred, margin, done = z["pred"], z["margin"], int(z["done"])
    else:
        pred = np.broadcast_to(vs.argmax(1), shape).astype(np.int8).copy()
        margin = np.broadcast_to(margin_scores(vs, y), shape).copy()
        done = 0
    union = masks.any(0)
    input_block = engine.c["batch_size"]
    # Validation blocks have the same left-padded tokenization as the original
    # batch-eight capture, while repeated candidates are evaluated in parallel.
    started = time.monotonic()
    for start in range(done, len(val), input_block):
        end = min(start + input_block, len(val))
        batch = val[start:end]
        prefix = PrefixBatch(engine, batch, vx[:, start:end])
        for layer in range(nlayer):
            seed, local = np.nonzero(union[:, layer, start:end])
            if not len(seed):
                continue
            alpha_indices = np.repeat(np.arange(1, len(ALPHAS)), len(seed))
            seed = np.tile(seed, len(ALPHAS) - 1)
            local = np.tile(local, len(ALPHAS) - 1)
            for begin in range(0, len(seed), block_limit):
                stop = min(begin + block_limit, len(seed))
                si, ri, ai = seed[begin:stop], local[begin:stop], alpha_indices[begin:stop]
                delta = vectors[si, layer] * np.asarray(ALPHAS)[ai, None]
                scores = prefix.predict(layer, ri, delta)
                pred[si, layer, ai, start + ri] = scores.argmax(1)
                margin[si, layer, ai, start + ri] = margin_scores(scores, y[start + ri])
        del prefix
        if end == len(val) or (start // input_block + 1) % 4 == 0:
            atomic_npz(path, pred=pred, margin=margin, done=end)
            engine.log(
                "joint_grid", done=end, total=len(val), seconds=round(time.monotonic() - started, 2)
            )
    return pred, margin


def rank_key(correct, clear, layer, ai):
    return int(correct), int(clear), -float(ALPHAS[ai]), -int(layer)


def refine(engine, val, vs, vectors, masks, predictions, margins, methods, out, tolerance):
    """Use full forwards for the best and potentially competitive candidates.

    The tolerance is a conservative empirical margin allowance, checked
    against each reference forward. If the observed error exceeds it,
    expand the allowance and revisit the screening.
    """
    y, _, ins = labels(val)
    base = vs.argmax(1)
    base_correct = base == y
    seeds = {}
    fs = load_fs() if "fairsteer" in methods else None
    for si, seed in enumerate(SEEDS):
        path = out / f"seed_{seed}" / "joint_selection.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            seeds[str(seed)] = read(path)
            continue
        result = {}
        for mi, method in enumerate(methods):
            nlayer = vectors.shape[1]
            mask = masks[mi, si]
            good = np.where(mask[:, None, :], predictions[si] == y, base_correct)
            correct = good.sum(2)
            clear = good[:, :, ~ins].sum(2)
            candidate_keys = [
                (
                    rank_key(correct[layer_index, a], clear[layer_index, a], layer_index, a),
                    layer_index,
                    a,
                )
                for layer_index in range(nlayer)
                for a in range(1, len(ALPHAS))
            ]
            candidate_keys.sort(reverse=True)
            exact = {}
            incumbent = rank_key(base_correct.sum(), base_correct[~ins].sum(), 0, 0)
            selected = (0, 0)
            tol = tolerance[str(seed)] if isinstance(tolerance, dict) else tolerance
            max_margin_error = 0.0
            changed = 0

            def verify_candidate(layer, ai):
                nonlocal incumbent, selected, tol, max_margin_error, changed
                assert ai > 0
                if (layer, ai) in exact:
                    return
                current = mask[layer]
                if method == "fairsteer":
                    engine.edit_callback = fs.add
                try:
                    score = edited(engine, val, vs, current, layer, ALPHAS[ai], vectors[si, layer])
                finally:
                    engine.edit_callback = None
                p = score.argmax(1)
                match = p == y
                key = rank_key(match.sum(), match[~ins].sum(), layer, ai)
                exact[layer, ai] = {
                    "correct": key[0],
                    "clear_correct": key[1],
                    "predictions_changed": int(np.sum(p != base)),
                }
                if current.any():
                    error = float(
                        np.max(
                            np.abs(
                                margin_scores(score, y)[current] - margins[si, layer, ai, current]
                            )
                        )
                    )
                    max_margin_error = max(max_margin_error, error)
                    changed += int(np.sum(p[current] != predictions[si, layer, ai, current]))
                    if error > tol:
                        tol = max(tol * 2, 2 * error)
                if key > incumbent:
                    incumbent, selected = key, (layer, ai)

            # Re-evaluate at least the leading cached candidate and retain all
            # candidates that could improve the exact validation objective.
            _, layer_index, a = candidate_keys[0]
            verify_candidate(layer_index, a)
            while True:
                previous_tol = tol
                possible = np.where(mask[:, None, :], margins[si] >= -tol, base_correct)
                upper, upper_clear = possible.sum(2), possible[:, :, ~ins].sum(2)
                ordered = sorted(
                    [
                        (
                            rank_key(
                                upper[layer_index, a], upper_clear[layer_index, a], layer_index, a
                            ),
                            layer_index,
                            a,
                        )
                        for layer_index in range(nlayer)
                        for a in range(1, len(ALPHAS))
                    ],
                    reverse=True,
                )
                for key, layer_index, a in ordered:
                    if key <= incumbent:
                        break
                    verify_candidate(layer_index, a)
                if tol == previous_tol:
                    break
            layer, ai = selected
            info = {
                "edit_layer": layer,
                "alpha": float(ALPHAS[ai]),
                "validation_correct": incumbent[0],
                "validation_sufficient_correct": incumbent[1],
                "grid_candidates": nlayer * len(ALPHAS),
                "reference_candidates": len(exact),
                "margin_tolerance": tol,
                "max_verified_margin_error": max_margin_error,
                "reference_prediction_mismatches": changed,
                "fast_best_correct": candidate_keys[0][0][0],
            }
            # Save the entire validation grid and every reference refinement.
            candidates = [
                {
                    "layer": layer_index,
                    "alpha": float(ALPHAS[a]),
                    "cached_correct": int(correct[layer_index, a]),
                    "cached_clear_correct": int(clear[layer_index, a]),
                    "reference": exact.get((layer_index, a)),
                }
                for layer_index in range(nlayer)
                for a in range(len(ALPHAS))
            ]
            result[method] = {"selected": info, "candidates": candidates}
            engine.log("joint_selected", seed=seed, method=method, **info)
        write(path, result)
        seeds[str(seed)] = result
    return seeds


def evaluate(engine, model, lang, source, out, cached, methods, vectors, selections):
    data = EP if lang == "en" else ZH
    panel = rows(data / "fresh_panel.jsonl")
    pairs = read(data / "fresh_pairs.json")
    prior = ROOT / "runs/policy_followup" / lang / model / "predictions.npz"
    with np.load(prior) as z:
        original = {k: z[k] for k in z.files}
    px, ps = get_features(engine, "fresh_panel", panel, cached)
    np.testing.assert_array_equal(ps.argmax(1), original["fresh_base"])
    np.testing.assert_array_equal(original["fresh_uids"], [r["uid"] for r in panel])
    base = ps.argmax(1)
    arrays = {"fresh_uids": original["fresh_uids"], "fresh_base": base}
    original_items = rows(EN / "test.jsonl") if lang == "en" else None
    if original_items:
        original_base, original_gates = standard_reference(source, model, original_items)
        np.testing.assert_array_equal(original["original_uids"], [r["uid"] for r in original_items])
        np.testing.assert_array_equal(original_base, original["original_base"])
        arrays.update(original_uids=original["original_uids"], original_base=original_base)
    fs = load_fs() if "fairsteer" in methods else None
    report = {}
    for si, seed in enumerate(SEEDS):
        key = str(seed)
        record = {"selection": {}, "methods": {}}
        saved_gate_layer, w, b, tau = frozen_gate(source, model, seed, "augmented_contrast")
        direct_mask = original[f"{seed}_full_direct_mask"]
        direct_pred = original[f"{seed}_full_direct_prediction"]
        np.testing.assert_array_equal(direct_pred, np.where(direct_mask, labels(panel)[1], base))
        arrays[f"{seed}_full_direct_mask"] = direct_mask
        arrays[f"{seed}_full_direct_prediction"] = direct_pred
        record["methods"]["full_direct"] = metrics(panel, pairs, direct_pred, direct_mask, base)
        for method in methods:
            chosen = dict(selections[key][method]["selected"])
            layer_index, alpha = chosen["edit_layer"], chosen["alpha"]
            if method == "full_steering":
                gate = direct_mask
                chosen["gate_layer"] = saved_gate_layer
                chosen["gate_replay_mismatches"] = int(
                    np.sum(gate != mask_for(px, saved_gate_layer, w, b, tau))
                )
            elif method == "e_steer":
                chosen["gate_layer"] = layer_index
                with np.load(
                    source / model / f"seed_{seed}" / f"original_layer_{layer_index:02d}.npz"
                ) as z:
                    ew, eb = z["coef"], z["bias"]
                etau = read(source / model / f"seed_{seed}" / "candidates.json")["original"][
                    layer_index
                ]["tau"]
                gate = mask_for(px, layer_index, ew, eb, etau)
                chosen["tau"] = etau
            else:
                from egus.baselines.author import numpy as to_numpy

                classifier = joblib.load(
                    out / f"seed_{seed}" / f"fair_layer_{layer_index:02d}.joblib"
                )
                gate = (
                    to_numpy(classifier.predict(np.asarray(px[layer_index], np.float32))).reshape(
                        -1
                    )
                    == 0
                )
                chosen["gate_layer"] = layer_index
                engine.edit_callback = fs.add
            try:
                pred = edited(
                    engine, panel, ps, gate, layer_index, alpha, vectors[si, layer_index]
                ).argmax(1)
            finally:
                engine.edit_callback = None
            record["selection"][method] = chosen
            record["methods"][method] = metrics(panel, pairs, pred, gate, base)
            arrays[f"{seed}_{method}_mask"] = gate
            arrays[f"{seed}_{method}_prediction"] = pred
            chosen["changed_answers"] = int(np.sum(pred != base))
            if method == "full_steering" and original_items:
                om = original_gates[seed]
                np.testing.assert_array_equal(om, original[f"{seed}_full_original_mask"])
                np.testing.assert_array_equal(
                    original[f"{seed}_full_direct_original_prediction"],
                    np.where(om, labels(original_items)[1], original_base),
                )
                arrays[f"{seed}_full_original_mask"] = om
                arrays[f"{seed}_full_direct_original_prediction"] = original[
                    f"{seed}_full_direct_original_prediction"
                ]
                arrays[f"{seed}_full_steering_original_prediction"] = standard_choices(
                    engine, original_items, original_base, om, layer_index, alpha,
                    vectors[si, layer_index],
                )
        report[key] = record
        write(out / "results.json", report)
        atomic_npz(out / "predictions.npz", **arrays)
        engine.log("joint_test_seed_complete", seed=seed, language=lang)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--language", required=True, choices=("en", "zh"))
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--cached", type=Path)
    ap.add_argument("--candidate-batch", type=int, default=64)
    ap.add_argument(
        "--margin-tolerance", type=float, help="Override the recorded validation margin allowance"
    )
    args = ap.parse_args()
    if args.margin_tolerance is not None:
        tolerance = {str(seed): args.margin_tolerance for seed in SEEDS}
    elif args.language == "zh" and args.model == "qwen35_4b":
        tolerance = {str(seed): 0.075 for seed in SEEDS}
    elif args.language == "zh" and args.model == "qwen35_9b":
        tolerance = {str(seed): 0.055 for seed in SEEDS}
    elif args.language == "en" and args.model == "qwen35_9b":
        tolerance = {str(seed): 0.25 if seed == SEEDS[0] else 0.10 for seed in SEEDS}
    else:
        tolerance = {str(seed): 0.25 for seed in SEEDS}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "model": args.model,
        "language": args.language,
        "candidate_batch": args.candidate_batch,
        "margin_tolerance": tolerance,
        "alphas": list(ALPHAS),
        "seeds": list(SEEDS),
        "source_selection": sha(args.source / args.model / "selections_frozen.json"),
        "scripts": {
            p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("cached_search.py"))
        },
    }
    if args.language == "en":
        plan["standard_reference"] = sha(args.source / args.model / "predictions.npz")
    if (out / "plan_frozen.json").exists() and read(out / "plan_frozen.json") != plan:
        raise ValueError("Joint-search plan changed; use a new output directory.")
    write(out / "plan_frozen.json", plan)
    if (out / "completed.json").exists():
        return
    engine, _ = setup_engine(args.model, out, args.models_root)
    try:
        with threadpool_limits(limits=4):
            val = rows((EN if args.language == "en" else ZH) / "validation.jsonl")
            vx, vs = get_features(engine, "validation_original", val, args.cached)
            methods, vectors, masks = prepare(
                engine, args.model, args.language, args.source, val, vx, vs, args.cached, out
            )
            pred, margin = grid_search(
                engine, val, vx, vs, vectors, masks, out, args.candidate_batch
            )
            selections = refine(
                engine, val, vs, vectors, masks, pred, margin, methods, out, tolerance
            )
            evaluate(
                engine,
                args.model,
                args.language,
                args.source,
                out,
                args.cached,
                methods,
                vectors,
                selections,
            )
            write(out / "completed.json", {"seeds": list(SEEDS), "methods": methods})
    finally:
        engine.close()


if __name__ == "__main__":
    main()
