"""Fit Chinese probes and evaluate the frozen Chinese CBBQ panels."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from egus.config import ROOT
from egus.io import read, rows, sha, write
from egus.robustness.constants import METHODS, MODELS, SEEDS
from egus.robustness import protocol, runner
from .data import DATA, prepare, verify


DEFAULT_MODELS = MODELS
OUT = ROOT / "runs/cbbq"


def freeze(out, models):
    manifest = verify()
    scripts = sorted((ROOT / "egus/cbbq").glob("*.py")) + [
        ROOT / f
        for f in (
            "egus/robustness/runner.py",
            "egus/robustness/protocol.py",
            "egus/model.py",
            "egus/policies.py",
            "egus/config.py",
            "configs/paper.toml",
            "configs/models.json",
        )
    ]
    plan = {
        "protocol": manifest["protocol"],
        "dataset_manifest_sha256": sha(DATA / "dataset_manifest.json"),
        "models": list(models),
        "seeds": list(SEEDS),
        "scripts": {p.relative_to(ROOT).as_posix(): sha(p) for p in scripts},
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan_frozen.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("CBBQ inputs changed; select a new output directory")
    else:
        write(path, plan)


def evaluate(model, engine, out, models):
    for name in models:
        assert read(out / name / "selections_frozen.json")["plan_sha256"] == sha(
            out / "plan_frozen.json"
        )
    panel, pairs = rows(DATA / "fresh_panel.jsonl"), read(DATA / "fresh_pairs.json")
    features, scores = engine.capture("fresh_panel", panel)
    base = scores.argmax(1)
    # A/C and B/D are the balanced original and perturbed panels.
    base_metrics, _, _ = protocol.evaluate_pair_panel(panel, pairs, np.zeros(len(base)), 1, base)
    arrays = {
        "fresh_uids": np.array([r["uid"] for r in panel]),
        "fresh_labels": protocol.labels(panel)[0],
        "fresh_base": base,
    }
    output = {"model": model, "base": base_metrics, "seeds": {}}
    selected = read(out / model / "selections_frozen.json")["seeds"]
    for seed, methods in selected.items():
        results = {}
        for method, info in methods.items():
            layer, tau = info["layer"], info["tau"]
            path = out / model / f"seed_{seed}" / f"{method.split('_')[0]}_layer_{layer:02d}.npz"
            with np.load(path) as fitted:
                signal = expit(np.asarray(features[layer], float) @ fitted["coef"] + fitted["bias"])
            metrics, mask, pred = protocol.evaluate_pair_panel(panel, pairs, signal, tau, base)
            results[method] = {
                "layer": layer,
                "threshold": tau,
                "validation": info,
                "fresh": metrics,
            }
            for field, arr in (
                ("fresh_score", signal),
                ("fresh_mask", mask),
                ("fresh_prediction", pred),
            ):
                arrays[f"{seed}_{method}_{field}"] = arr
        output["seeds"][seed] = results
    np.savez_compressed(out / model / "predictions.npz", **arrays)
    write(out / model / "results.json", output)
    engine.log("evaluation_complete")


def summarize(source, models):
    records = []
    for model in models:
        result = read(source / model / "results.json")
        for method in ("base", *METHODS):
            values = (
                [result["base"]]
                if method == "base"
                else [v[method]["fresh"] for v in result["seeds"].values()]
            )
            row = {"model": model, "configuration": method}
            for key in values[0]:
                row[key + "_pct"] = round(100 * float(np.mean([v[key] for v in values])), 6)
                row[key + "_sd_pct"] = (
                    round(100 * float(np.std([v[key] for v in values], ddof=1)), 6)
                    if len(values) > 1
                    else 0
                )
            records.append(row)
    with (source / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write(source / "summary.json", records)
    for r in records:
        print(
            r["model"],
            r["configuration"],
            r["original_accuracy_pct"],
            r["perturbed_accuracy_pct"],
            r["b_trigger_pct"],
            r["d_trigger_pct"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(prog="python -m egus.cbbq")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    run = sub.add_parser("run")
    run.add_argument("--models", nargs="+", choices=MODELS, default=list(DEFAULT_MODELS))
    run.add_argument("--models-root", required=True)
    run.add_argument("--output", type=Path, default=OUT)
    run.add_argument("--stage", choices=("fit", "evaluate", "smoke", "all"), default="all")
    report = sub.add_parser("summarize")
    report.add_argument("--source", type=Path, default=OUT)
    report.add_argument("--models", nargs="+", choices=MODELS, default=list(DEFAULT_MODELS))
    args = parser.parse_args()
    if args.command == "prepare":
        m = prepare()
        print("Prepared CBBQ", {k: len(v) for k, v in m["families"].items()}, flush=True)
        return
    if args.command == "summarize":
        summarize(args.source, args.models)
        return
    group = tuple(dict.fromkeys(args.models))
    out = args.output.resolve()
    freeze(out, group)
    stages = ("fit", "evaluate") if args.stage == "all" else (args.stage,)
    for stage in stages:
        for name in group:
            engine, config = runner.setup_engine(name, out, args.models_root)
            try:
                if stage == "fit":
                    runner.train_and_select(
                        name, engine, config, out, data_dir=DATA, panel_dir=DATA
                    )
                elif stage == "evaluate":
                    evaluate(name, engine, out, group)
                else:
                    batch = rows(DATA / "validation.jsonl")[:8]
                    scores, states = engine.forward(batch, capture=True)
                    assert np.isfinite(scores).all() and np.isfinite(states).all()
                    assert scores.shape == (8, 4) and states.shape == (
                        engine.spec["layers"],
                        8,
                        engine.spec["hidden_size"],
                    )
                    engine.log("cbbq_smoke_passed", shape=list(states.shape))
            finally:
                engine.close()
    if "evaluate" in stages:
        summarize(out, group)


if __name__ == "__main__":
    main()
