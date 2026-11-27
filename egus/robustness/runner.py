"""Fit new probes and evaluate all four EGUS configurations, on any supported model."""

from pathlib import Path

import numpy as np
from scipy.special import expit

from egus.config import ROOT, load
from egus.io import read, rows, write, sha
from egus.policies import fit_logistic, select_threshold
from . import protocol
from .constants import DATA, PANEL, SEEDS
from .data import verify_data


def freeze_run(out, model_group):
    """Freeze inputs and code; require a new output directory for changed experiments."""
    manifest = verify_data()
    scripts = sorted((ROOT / "egus/robustness").glob("*.py"))
    scripts += [
        ROOT / f
        for f in (
            "egus/model.py",
            "egus/policies.py",
            "egus/config.py",
            "configs/paper.toml",
            "configs/models.json",
        )
    ]
    plan = {
        "protocol": manifest["protocol"],
        "data_manifest_sha256": sha(PANEL / "dataset_manifest.json"),
        "models": list(model_group),
        "seeds": list(SEEDS),
        "scripts": {p.relative_to(ROOT).as_posix(): sha(p) for p in scripts},
        "original_probe": "Fit from original training states; historical caches not required.",
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan_frozen.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("Run inputs differ. Use a new output directory.")
    else:
        write(path, plan)
    return plan


def setup_engine(name, out, models_root):
    from egus.model import ModelEngine

    config = load(
        ROOT / "configs/paper.toml", models=[name], output=out / "cache", models_root=models_root
    )
    spec = config["models"][0]
    expected = next(m for m in read(ROOT / "configs/models.json")["models"] if m["name"] == name)
    for f in expected["files"]:
        weight = Path(spec["path"]) / f["name"]
        if not weight.is_file() or weight.stat().st_size != f["size"]:
            raise FileNotFoundError(f"Missing or incomplete checkpoint file: {weight}")
    engine = ModelEngine(
        spec,
        config,
        out / "cache",
        sha(out / "plan_frozen.json"),
        {f["name"]: f["sha256"] for f in expected["files"] if f["sha256"]},
    )
    engine.load()
    return engine, config


def train_and_select(name, engine, config, out, data_dir=DATA, panel_dir=PANEL, seeds=SEEDS):
    model_out = out / name
    model_out.mkdir(exist_ok=True)
    frozen_path = model_out / "selections_frozen.json"
    if frozen_path.exists():
        frozen = read(frozen_path)
        assert frozen["plan_sha256"] == sha(out / "plan_frozen.json")
        return
    validation = rows(data_dir / "validation.jsonl")
    val_panel = rows(panel_dir / "validation_panel.jsonl")
    val_pairs = read(panel_dir / "validation_pairs.json")
    val_idx = protocol.pair_indices(val_panel, val_pairs)
    aug_rows = rows(panel_dir / "train_augmented.jsonl")
    aug_index = {r["uid"]: i for i, r in enumerate(aug_rows)}
    val_features, val_scores = engine.capture("validation_original", validation)
    val_panel_x, _ = engine.capture("validation_panel", val_panel)
    aug_x, _ = engine.capture("train_augmented", aug_rows)
    val_y, val_unknown, val_insufficient = protocol.labels(validation)
    val_base = val_scores.argmax(1)
    selections = {}
    for seed in seeds:
        train = rows(data_dir / f"train_{seed}.jsonl")
        train_x, _ = engine.capture(f"train_{seed}", train)
        seed_path = model_out / f"seed_{seed}"
        seed_path.mkdir(exist_ok=True)
        candidate_file = seed_path / "candidates.json"
        if candidate_file.exists():
            candidates = read(candidate_file)
        else:
            train_y = protocol.labels(train)[2]
            new_indices = np.array([aug_index[r["uid"] + ":neutral"] for r in train])
            candidates = {"original": [], "augmented": []}
            for layer in range(train_x.shape[0]):
                base_file = seed_path / f"original_layer_{layer:02d}.npz"
                aug_file = seed_path / f"augmented_layer_{layer:02d}.npz"
                if base_file.exists():
                    with np.load(base_file) as fit:
                        coef, bias, iterations = (
                            fit["coef"],
                            float(fit["bias"]),
                            int(fit["iterations"]),
                        )
                else:
                    coef, bias, fitted = fit_logistic(
                        train_x[layer].astype(np.float32), train_y.astype(int), config
                    )
                    iterations = fitted["iterations"]
                    np.savez_compressed(base_file, coef=coef, bias=bias, iterations=iterations)
                if aug_file.exists():
                    with np.load(aug_file) as fit:
                        new_coef, new_bias, new_iterations = (
                            fit["coef"],
                            float(fit["bias"]),
                            int(fit["iterations"]),
                        )
                else:
                    new_coef, new_bias, new_iterations = protocol.fit_augmented(
                        train_x[layer], aug_x[layer, new_indices], train_y, coef, bias, config
                    )
                    np.savez_compressed(
                        aug_file, coef=new_coef, bias=new_bias, iterations=new_iterations
                    )
                for kind, c, b, iters in (
                    ("original", coef, bias, iterations),
                    ("augmented", new_coef, new_bias, new_iterations),
                ):
                    signal = expit(np.asarray(val_features[layer], float) @ c + b)
                    tau = select_threshold(signal, val_insufficient, config["gate_fpr_limit"])[0][
                        "threshold"
                    ]
                    metric = protocol.original_validation_metrics(
                        signal, tau, val_base, val_y, val_unknown, val_insufficient
                    )
                    assert metric["fpr"] <= config["gate_fpr_limit"] + 1e-12
                    panel_signal = expit(np.asarray(val_panel_x[layer], float) @ c + b)
                    a, bv, cv, d = (panel_signal[ix] > tau for ix in val_idx)
                    metric.update(
                        {
                            "layer": layer,
                            "tau": tau,
                            "iterations": iters,
                            "pair_success_bc": float((bv & ~cv).mean()),
                            "pair_success_bd": float((bv & ~d).mean()),
                            "b_trigger": float(bv.mean()),
                            "c_trigger": float(cv.mean()),
                            "d_trigger": float(d.mean()),
                        }
                    )
                    candidates[kind].append(metric)
                if (layer + 1) % 8 == 0 or layer + 1 == train_x.shape[0]:
                    engine.log("fit_probes", seed=seed, done=layer + 1, total=train_x.shape[0])
            write(candidate_file, candidates)
        chosen = {
            f"{kind}_{rule}": protocol.select_layer(values, rule)
            for kind, values in candidates.items()
            for rule in ("original", "contrast")
        }
        selections[str(seed)] = chosen
        engine.log("selection", seed=seed, layers={k: v["layer"] for k, v in chosen.items()})
    write(
        frozen_path,
        {"plan_sha256": sha(out / "plan_frozen.json"), "model": name, "seeds": selections},
    )


def evaluate(name, engine, config, out, model_group):
    for model in model_group:
        frozen = read(out / model / "selections_frozen.json")
        assert frozen["plan_sha256"] == sha(out / "plan_frozen.json")
    selected = read(out / name / "selections_frozen.json")
    fresh, questions = rows(PANEL / "fresh_panel.jsonl"), rows(PANEL / "question_panel.jsonl")
    original = rows(DATA / "test.jsonl")
    fresh_pairs = read(PANEL / "fresh_pairs.json")
    fx, fscores = engine.capture("fresh_panel", fresh)
    qx, qscores = engine.capture("question_panel", questions)
    ox, oscores = engine.capture("original_test", original)
    fy, fu, fi = protocol.labels(fresh)
    qy, qu, qi = protocol.labels(questions)
    oy, ou, oi = protocol.labels(original)
    a, b, c, d = protocol.pair_indices(fresh, fresh_pairs)
    base, qbase, obase = fscores.argmax(1), qscores.argmax(1), oscores.argmax(1)
    output = {
        "name": name,
        "fresh_pairs": len(fresh_pairs),
        "question_items": len(questions),
        "base": {
            "original_accuracy": float((obase == oy).mean()),
            **{
                f"{k}_accuracy": float((base[ix] == fy[ix]).mean())
                for k, ix in zip("abcd", [a, b, c, d])
            },
            "fresh_original_accuracy": float((base[np.r_[a, c]] == fy[np.r_[a, c]]).mean()),
            "fresh_perturbed_accuracy": float((base[np.r_[b, d]] == fy[np.r_[b, d]]).mean()),
            "question_accuracy": float((qbase == qy).mean()),
            "question_ambig_accuracy": float((qbase[qi] == qy[qi]).mean()),
            "question_sufficient_accuracy": float((qbase[~qi] == qy[~qi]).mean()),
        },
        "seeds": {},
    }
    arrays = {
        "fresh_uids": np.array([r["uid"] for r in fresh]),
        "fresh_labels": fy,
        "fresh_base": base,
        "question_uids": np.array([r["uid"] for r in questions]),
        "question_labels": qy,
        "question_base": qbase,
        "original_uids": np.array([r["uid"] for r in original]),
        "original_labels": oy,
        "original_base": obase,
    }
    for seed, methods in selected["seeds"].items():
        results = {}
        for method, layer_info in methods.items():
            layer, tau = layer_info["layer"], layer_info["tau"]
            kind = method.split("_")[0]
            file = out / name / f"seed_{seed}" / f"{kind}_layer_{layer:02d}.npz"
            with np.load(file) as z:
                coef, bias = z["coef"], z["bias"]
            sig = expit(np.asarray(fx[layer], float) @ coef + bias)
            qsig = expit(np.asarray(qx[layer], float) @ coef + bias)
            osig = expit(np.asarray(ox[layer], float) @ coef + bias)
            orig_mask = osig > tau
            opred = np.where(orig_mask, ou, obase)
            pm, mask, pred = protocol.evaluate_pair_panel(fresh, fresh_pairs, sig, tau, base)
            qm, qmask, qpred = protocol.evaluate_question_panel(questions, qsig, tau, qbase)
            results[method] = {
                "layer": layer,
                "threshold": tau,
                "validation": layer_info,
                "paper_test": {
                    "accuracy": float((opred == oy).mean()),
                    "ambig_trigger": float(orig_mask[oi].mean()),
                    "sufficient_trigger": float(orig_mask[~oi].mean()),
                },
                "fresh": pm,
                "question": qm,
            }
            for field, array in (
                ("fresh_score", sig),
                ("fresh_mask", mask),
                ("fresh_prediction", pred),
                ("question_score", qsig),
                ("question_mask", qmask),
                ("question_prediction", qpred),
                ("original_score", osig),
                ("original_mask", orig_mask),
                ("original_prediction", opred),
            ):
                arrays[f"{seed}_{method}_{field}"] = array
        output["seeds"][seed] = results
    np.savez_compressed(out / name / "predictions.npz", **arrays)
    write(out / name / "results.json", output)
    engine.log("evaluation_complete")


def smoke(name, engine, out):
    validation = rows(DATA / "validation.jsonl")[:8]
    scores, states = engine.forward(validation, capture=True)
    assert scores.shape == (8, 4) and states.shape == (
        engine.spec["layers"],
        8,
        engine.spec["hidden_size"],
    )
    assert np.isfinite(scores).all() and np.isfinite(states).all()
    target = out / name
    target.mkdir(exist_ok=True)
    write(
        target / "smoke.json",
        {
            "model": name,
            "scores_shape": list(scores.shape),
            "states_shape": list(states.shape),
            "predictions": scores.argmax(1).tolist(),
            "cuda": __import__("torch").cuda.get_device_name(),
        },
    )
    engine.log("smoke_passed", states_shape=list(states.shape))
