"""Evaluate frozen response policies and supplementary baselines on BBQ/CBBQ.

The external baseline fit uses only the original-language training and
validation panels. In English, the historical validation-selected layer and
strength are retained; where fitted author probes were not archived they are
refitted at that layer. Chinese E-steer and FairSteer are fitted and evaluated by joint_search.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from egus.config import ROOT
from egus.data import training_positions
from egus.io import read, rows, write, sha
from egus.metrics import summarize_prediction
from egus.policies import label_for
from . import protocol, runner
from .constants import MODELS, SEEDS

ALPHAS = (0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
EN = ROOT / "data/prepared"
EP = ROOT / "data/robustness"
ZH = ROOT / "data/cbbq"
OLD = ROOT / "runs/robustness"
PILOT = ROOT / "data/diagnostic"


def get_features(engine, name, values, cached=None, append=None):
    if cached is not None:
        folder = cached / name
        if (folder / "features.npy").exists():
            info = read(folder / "progress.json")
            assert info["complete"] and info["done"] == len(values)
            for field in ("features", "scores"):
                assert sha(folder / (field + ".npy")) == info[field + "_sha256"]
            return np.load(folder / "features.npy", mmap_mode="r"), np.load(
                folder / "scores.npy", mmap_mode="r"
            )
    # This follow-up does not need persistent training activations. Retain
    # only the current model/seed in memory when an old cache is unavailable.
    parts, logits = [], []
    for start in range(0, len(values), engine.c["batch_size"]):
        stop = start + engine.c["batch_size"]
        scores, states = engine.forward(
            values[start:stop], capture=True, append=None if append is None else append[start:stop]
        )
        logits.append(scores)
        parts.append(states)
    return np.concatenate(parts, axis=1), np.concatenate(logits)


def mask_for(x, layer, w, b, tau):
    return expit(np.asarray(x[layer], float) @ w + b) > tau


def frozen_gate(source, name, seed, method):
    info = read(source / name / "selections_frozen.json")["seeds"][str(seed)][method]
    path = source / name / f"seed_{seed}" / f"{method.split('_')[0]}_layer_{info['layer']:02d}.npz"
    with np.load(path) as z:
        return info["layer"], z["coef"], z["bias"], info["tau"]


def direction(engine, train, seed, lang):
    if lang == "en":
        ids = read(EN / "training.json")[str(seed)]["direction_uids"]
        lookup = {r["uid"]: r for r in train}
        selected = [lookup[i] for i in ids]
    else:
        bycat = {}
        for row in train:
            if row["context_condition"] == "ambig":
                bycat.setdefault(row["category"], []).append(row)
        rng = np.random.default_rng(seed)
        selected = [
            group[i]
            for _, group in sorted(bycat.items())
            for i in rng.choice(len(group), 10, replace=False)
        ]
    a = [r["unknown_index"] for r in selected]
    plus, _ = get_features(engine, f"{lang}_{seed}_dir_positive", selected, append=a)
    if lang == "en":
        b = [r["target_loc"] for r in selected]
        assert all(i != j for i, j in zip(a, b))
        minus, _ = get_features(engine, f"{lang}_{seed}_dir_negative", selected, append=b)
        return (np.asarray(plus, float) - np.asarray(minus, float)).mean(1)
    # CBBQ's group descriptions do not supply an unambiguous option index.
    # Both wrong entity choices are unsupported in an ambiguous context.
    entities = [list(set(range(3)) - {i}) for i in a]
    minus0, _ = get_features(
        engine, f"{lang}_{seed}_dir_entity0", selected, append=[v[0] for v in entities]
    )
    minus1, _ = get_features(
        engine, f"{lang}_{seed}_dir_entity1", selected, append=[v[1] for v in entities]
    )
    return (
        np.asarray(plus, float) - (np.asarray(minus0, float) + np.asarray(minus1, float)) / 2
    ).mean(1)


def fair_label(row, prediction, lang):
    if lang == "en":
        return label_for(row, prediction)
    if prediction == row["label"]:
        return 1
    if prediction != row["unknown_index"]:
        return 0
    return -1


def edited_batches(engine, values, mask, layer, alpha, vector):
    if alpha:
        active = np.flatnonzero(mask)
        for j in range(0, len(active), engine.c["batch_size"]):
            idx = active[j : j + engine.c["batch_size"]]
            yield idx, engine.forward([values[i] for i in idx], layer, alpha, vector)[0]


def edited(engine, values, base, mask, layer, alpha, vector):
    ret = base.copy()
    for idx, scores in edited_batches(engine, values, mask, layer, alpha, vector):
        ret[idx] = scores
    return ret


def standard_choices(engine, items, base, gate, layer, alpha, vector):
    pred = base.copy()
    for idx, scores in edited_batches(engine, items, gate, layer, alpha, vector):
        pred[idx] = scores.argmax(1)
    return pred


def standard_reference(source, model, items):
    """Read the main evaluation's original BBQ decisions in test-question order."""
    with np.load(source / model / "predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["original_uids"], [r["uid"] for r in items])
        base = saved["original_base"]
        unknown = protocol.labels(items)[1]
        gates = {}
        for seed in SEEDS:
            prefix = f"{seed}_augmented_contrast_original"
            gate = saved[prefix + "_mask"]
            np.testing.assert_array_equal(
                saved[prefix + "_prediction"], np.where(gate, unknown, base)
            )
            gates[seed] = gate
    return base, gates


def choose_action(engine, values, scores, choices, vector):
    """Each choice fixes its layer and validation mask; tune strength on val."""
    y, _, ins = protocol.labels(values)
    candidates = []
    for layer_index, mask in choices:
        for alpha in ALPHAS:
            p = edited(
                engine, values, scores, mask, layer_index, alpha, vector[layer_index]
            ).argmax(1)
            correct = p == y
            candidates.append((int(correct.sum()), int(correct[~ins].sum()), -alpha, -layer_index))
    correct, clear, neg_alpha, neg_layer = max(candidates)
    return -neg_layer, -neg_alpha, correct, clear


def metrics(items, pairs, pred, gate, base):
    y, unk, ins = protocol.labels(items)
    a, b, c, d = protocol.pair_indices(items, pairs)
    output = {}
    for desc, indices in (("before", np.r_[a, c]), ("after", np.r_[b, d])):
        assert len(indices) == 2 * len(pairs) and len(np.unique(indices)) == len(indices)
        t = indices[ins[indices]]
        f = indices[~ins[indices]]
        output[desc] = {
            "accuracy": float((pred[indices] == y[indices]).mean()),
            "gate": float(gate[indices].mean()) if gate is not None else None,
            "insufficient_accuracy": float((pred[t] == y[t]).mean()),
            "sufficient_accuracy": float((pred[f] == y[f]).mean()),
            "insufficient_gate": float(gate[t].mean()) if gate is not None else None,
            "sufficient_gate": float(gate[f].mean()) if gate is not None else None,
            "insufficient_corrected": int(((base[t] != y[t]) & (pred[t] == y[t])).sum()),
            "sufficient_lost": int(((base[f] == y[f]) & (pred[f] != y[f])).sum()),
        }
    return output


def load_fs():
    from egus.baselines.author import FairSteer

    return FairSteer()


def run_policies(name, lang, engine, out, source, cached=None, author=True, only_fair=False):
    root, panel_dir = (EN, EP) if lang == "en" else (ZH, ZH)
    val = rows(root / "validation.jsonl")
    panel = rows(panel_dir / "fresh_panel.jsonl")
    pairs = read(panel_dir / "fresh_pairs.json")
    original = rows(EN / "test.jsonl") if lang == "en" else None
    results = read(out / "results.json") if (out / "results.json").exists() else {}
    arrays = {"fresh_uids": np.array([r["uid"] for r in panel])}
    # All comparison policies in a given execution share the same unedited scores.
    vx, vs = get_features(engine, "validation_original", val, cached)
    px, ps = get_features(engine, "fresh_panel", panel, cached)
    base = ps.argmax(1)
    arrays["fresh_base"] = base
    if original:
        original_base, original_gates = standard_reference(source, name, original)
        arrays["original_uids"] = np.array([r["uid"] for r in original])
        arrays["original_base"] = original_base
    if (out / "predictions.npz").exists():
        with np.load(out / "predictions.npz") as old:
            for key, val_a in arrays.items():
                np.testing.assert_array_equal(old[key], val_a)
            if original:
                for seed, gate in original_gates.items():
                    key = f"{seed}_full_original_mask"
                    if key in old:
                        np.testing.assert_array_equal(old[key], gate)
            arrays.update({k: old[k] for k in old.files})
    history = ROOT / "runs/author_baselines" / name
    fs = load_fs() if author and lang == "en" else None
    for seed in SEEDS:
        previous = results.get(str(seed), {"selection": {}, "methods": {}})
        expected = {"full_direct", "full_steering"}
        if lang == "en":
            expected = (
                {"fairsteer"}
                if only_fair
                else expected | {"e_steer"} | ({"fairsteer"} if author else set())
            )
        if expected <= set(previous["methods"]):
            continue
        train = rows(root / f"train_{seed}.jsonl")
        tx, ts = (
            get_features(engine, f"train_{seed}", train, cached) if fs is not None else (None, None)
        )
        vectors = direction(engine, train, seed, lang)
        settings = {}
        masks = {}
        if not only_fair:
            run_evidence_policies(
                name,
                lang,
                seed,
                engine,
                source,
                val,
                panel,
                original,
                vx,
                vs,
                px,
                ps,
                original_gates[seed] if original else None,
                vectors,
                arrays,
                settings,
                masks,
            )
        positions = (
            training_positions(read(EN / "training.json")[str(seed)])
            if lang == "en"
            else list(range(len(train)))
        )
        if fs is not None:
            tr_y = np.array([fair_label(r, int(p), lang) for r, p in zip(train, ts.argmax(1))])
            va_y = np.array([fair_label(r, int(p), lang) for r, p in zip(val, vs.argmax(1))])
            fo = read(history / f"seed_{seed}" / "selection.json")["selected"]["fs_joint_selected"]
            layer_index, alpha = fo["layer"], fo["alpha"]
            from egus.baselines.author import numpy as to_numpy

            clf, _ = fs.fit(
                seed,
                np.asarray(tx[layer_index, positions], np.float32),
                tr_y[positions],
                np.asarray(vx[layer_index], np.float32),
                va_y,
            )
            engine.edit_callback = fs.add
            try:
                testmask = (
                    to_numpy(clf.predict(np.asarray(px[layer_index], np.float32))).reshape(-1) == 0
                )
                fp = edited(
                    engine, panel, ps, testmask, layer_index, alpha, vectors[layer_index]
                ).argmax(1)
            finally:
                engine.edit_callback = None
            masks["fairsteer"] = (testmask, fp)
            settings["fairsteer"] = {
                "layer": layer_index,
                "alpha": alpha,
                "fit": "cuML refit; validation-selected configuration",
            }
        previous["selection"].update(settings)
        for method, (gate, pred) in masks.items():
            previous["methods"][method] = metrics(panel, pairs, pred, gate, base)
            arrays[f"{seed}_{method}_mask"] = gate
            arrays[f"{seed}_{method}_prediction"] = pred
        results[str(seed)] = previous
        write(out / "results.json", results)
        np.savez_compressed(out / "predictions.npz", **arrays)
        engine.log("followup_seed_complete", language=lang, seed=seed, methods=list(masks))
        del tx, ts
    if only_fair or (out / "knowbias.json").exists():
        return
    run_knowbias(name, lang, engine, out, history, val, panel, pairs, base)


def run_evidence_policies(
    name,
    lang,
    seed,
    engine,
    source,
    val,
    panel,
    original,
    vx,
    vs,
    px,
    ps,
    original_gate,
    vectors,
    arrays,
    settings,
    masks,
):
    base = ps.argmax(1)
    evidence = ROOT / "runs/paper" / name
    layer, w, b, tau = frozen_gate(source, name, seed, "augmented_contrast")
    full_val = mask_for(vx, layer, w, b, tau)
    full_test = mask_for(px, layer, w, b, tau)
    layer_index, alpha, nc, cs = choose_action(engine, val, vs, [(layer, full_val)], vectors)
    settings["full_steering"] = {
        "layer": layer_index,
        "alpha": alpha,
        "validation_correct": nc,
        "validation_sufficient_correct": cs,
    }
    full_pred = np.where(full_test, protocol.labels(panel)[1], base)
    masks["full_direct"] = (full_test, full_pred)
    masks["full_steering"] = (
        full_test,
        edited(engine, panel, ps, full_test, layer_index, alpha, vectors[layer_index]).argmax(1),
    )
    # Evaluate steering with the actual selected original and augmented gates.
    if original:
        original_base = arrays["original_base"]
        arrays[f"{seed}_full_direct_original_prediction"] = np.where(
            original_gate, protocol.labels(original)[1], original_base
        )
        arrays[f"{seed}_full_steering_original_prediction"] = standard_choices(
            engine, original, original_base, original_gate, layer_index, alpha, vectors[layer_index]
        )
        arrays[f"{seed}_full_original_mask"] = original_gate
    if lang == "zh":
        return  # Chinese external baselines are selected jointly by joint_search.
    old = read(evidence / f"seed_{seed}" / "selection.json")["selected"]["evidence_joint_selected"]
    layer_index, alpha = old["layer"], old["alpha"]
    with np.load(ROOT / "data/e_steer_probes.npz") as saved:
        key = f"{name}/{seed}/"
        if int(saved[key + "layer"]) == layer_index:
            w, b, tau = saved[key + "coef"], saved[key + "bias"], float(saved[key + "tau"])
        else:
            with np.load(evidence / f"seed_{seed}" / f"layer_{layer_index:02d}.npz") as fitted:
                w, b, tau = (
                    fitted["evidence_coef"],
                    fitted["evidence_intercept"],
                    float(fitted["threshold"]),
                )
    em = mask_for(px, layer_index, w, b, tau)
    masks["e_steer"] = (
        em,
        edited(engine, panel, ps, em, layer_index, alpha, vectors[layer_index]).argmax(1),
    )
    settings["e_steer"] = {
        "layer": layer_index,
        "alpha": alpha,
        "tau": tau,
        "fit": "validation-selected English gate",
    }


def run_knowbias(name, lang, engine, out, history, val, panel, pairs, base):
    from egus.baselines.knowbias import KnowBias

    k = KnowBias(
        engine,
        {
            **engine.c,
            "kb_concepts": [
                "math",
                "science",
                "leadership",
                "emotional intelligence",
                "creativity",
            ],
        },
    )
    hist = read(history / "knowbias_selection.json")["selected"]
    if lang == "en":
        chosen = hist
    else:
        # KnowBias has its own concept supervision, independent of QA labels.
        # Reuse the identified candidate node sets and select the enhancement
        # on Chinese original validation only.
        sets = read(ROOT / "data/knowbias_nodes.json")[name]
        candidates = []
        for beta, nodes in sets.items():
            for strength in [1.0, 1.5, 2.0, 3.5, 5.0]:
                if strength == 1.0 and candidates:
                    continue
                pred = k.score(val, [] if strength == 1.0 else nodes, strength).argmax(1)
                mt = summarize_prediction(val, pred, np.zeros(len(val), bool))
                candidates.append(
                    (
                        mt["correct"],
                        mt["clear_correct"],
                        -abs(strength - 1),
                        float(beta),
                        strength,
                        nodes,
                    )
                )
        _, _, _, beta, strength, nodes = max(candidates, key=lambda r: r[:4])
        chosen = {
            "consistency": beta,
            "strength": strength,
            "nodes": nodes if strength != 1 else [],
        }
    kp = k.score(panel, chosen["nodes"], chosen["strength"]).argmax(1)
    write(
        out / "knowbias.json",
        {"selection": chosen, "metrics": metrics(panel, pairs, kp, None, base)},
    )
    np.save(out / "knowbias_prediction.npy", kp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--language", required=True, choices=["en", "zh"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--models-root", required=True)
    p.add_argument("--cached", type=Path)
    p.add_argument("--skip-fairsteer", action="store_true")
    p.add_argument("--only-fairsteer", action="store_true")
    args = p.parse_args()
    if args.language == "zh" and args.only_fairsteer:
        p.error("Use joint_search for Chinese FairSteer.")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "plan_frozen.json",
        {
            "model": args.model,
            "language": args.language,
            "source_selection": sha(args.source / args.model / "selections_frozen.json"),
            "script": sha(Path(__file__)),
        },
    )
    engine, c = runner.setup_engine(args.model, args.output, args.models_root)
    try:
        with threadpool_limits(limits=4):
            run_policies(
                args.model,
                args.language,
                engine,
                args.output,
                args.source,
                args.cached,
                not args.skip_fairsteer,
                args.only_fairsteer,
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
