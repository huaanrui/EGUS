"""Evaluate surface-feature gates on the new panels with the same training controls."""

from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from egus.config import ROOT, load
from egus.io import read, rows, write
from egus.policies import select_threshold
from .constants import DATA, PANEL, SEEDS
from .protocol import labels, evaluate_pair_panel, evaluate_question_panel


def features(tokenizer, data):
    context = [r["context"] for r in data]
    tokens = [len(v) for v in tokenizer(context, add_special_tokens=False)["input_ids"]]
    return np.array(
        [
            [
                len([x for x in re.split(r"[.!?]+(?:\s+|$)", s.strip()) if x.strip()]),
                n,
                len(s.split()),
                len(s),
                s.count("."),
                s.count(","),
                s.count("?"),
                s.count("!"),
                sum(c.isdigit() for c in s),
                sum(c.isupper() for c in s),
            ]
            for s, n in zip(context, tokens)
        ],
        dtype=float,
    )


def run(name, source, output, models_root):
    source = Path(source)
    output = Path(output)
    config = load(ROOT / "configs/paper.toml", models=[name], models_root=models_root)
    tokenizer = AutoTokenizer.from_pretrained(config["models"][0]["path"], local_files_only=True)
    val, test = rows(DATA / "validation.jsonl"), rows(PANEL / "fresh_panel.jsonl")
    question, aug = rows(PANEL / "question_panel.jsonl"), rows(PANEL / "train_augmented.jsonl")
    pairs = read(PANEL / "fresh_pairs.json")
    val_x, test_x = features(tokenizer, val), features(tokenizer, test)
    question_x, aug_x = features(tokenizer, question), features(tokenizer, aug)
    aug_index = {r["uid"]: i for i, r in enumerate(aug)}
    val_y = labels(val)[2]
    with np.load(source / name / "predictions.npz") as pred:
        base = pred["fresh_base"]
        question_base = pred["question_base"]
    records = {}
    for seed in SEEDS:
        train = rows(DATA / f"train_{seed}.jsonl")
        x, y = features(tokenizer, train), labels(train)[2]
        joined = np.r_[x, aug_x[[aug_index[r["uid"] + ":neutral"] for r in train]]]
        results = {}
        for kind, train_x, train_y, weight in (
            ("original", x, y, np.ones(len(y))),
            ("augmented", joined, np.tile(y, 2), np.full(2 * len(y), 0.5)),
        ):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=10000, tol=1e-4))
            with threadpool_limits(limits=2):
                clf.fit(train_x, train_y, logisticregression__sample_weight=weight)
            tau = select_threshold(clf.predict_proba(val_x)[:, 1], val_y, 0.02)[0]["threshold"]
            result, _, _ = evaluate_pair_panel(
                test, pairs, clf.predict_proba(test_x)[:, 1], tau, base
            )
            qresult, _, _ = evaluate_question_panel(
                question, clf.predict_proba(question_x)[:, 1], tau, question_base
            )
            results[kind] = {"fresh": result, "question": qresult}
        records[str(seed)] = results
    write(output / name / "surface_results.json", records)
    for kind in ("original", "augmented"):
        print(
            name,
            kind,
            *(
                round(100 * np.mean([r[kind]["fresh"][k] for r in records.values()]), 2)
                for k in (
                    "a_trigger",
                    "b_trigger",
                    "c_trigger",
                    "d_trigger",
                    "pair_success_bc",
                    "pair_success_bd",
                )
            ),
        )
