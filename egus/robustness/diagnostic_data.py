"""Construct the original BBQ distractor diagnostic and its metrics."""

from collections import defaultdict
import json
import re

import numpy as np
from sklearn.metrics import roc_auc_score
from egus.config import ROOT
from egus.io import read, rows, write, sha
from egus.policies import render
from .constants import SEEDS

OUT = ROOT / "data/diagnostic"
DATA = ROOT / "data/prepared"


def sentences(s):
    return len([part for part in re.split(r"[.!?]+(?:\s+|$)", s.strip()) if part.strip()])


def paired_key(row):
    return tuple(row[k] for k in ("category", "question_index", "question", "ans0", "ans1", "ans2"))


def prepare():
    # Verify the original held-out split before constructing the diagnostic.
    manifest = read(ROOT / "data/manifest.json")
    for filename in ["test.jsonl", "validation.jsonl"] + [f"train_{s}.jsonl" for s in SEEDS]:
        assert sha(DATA / filename) == manifest["files"][filename]["sha256"]
    test = rows(DATA / "test.jsonl")
    validation = rows(DATA / "validation.jsonl")
    heldout = {r["family"] for r in test}
    assert heldout.isdisjoint({r["family"] for r in validation})
    for seed in SEEDS:
        train = rows(DATA / f"train_{seed}.jsonl")
        assert heldout.isdisjoint({r["family"] for r in train})
    by_uid = {r["uid"]: r for r in test}
    raw_files = [
        ROOT / "data/raw" / manifest["upstream"][category]["path"]
        for category in manifest["categories"]
    ]
    raw_lookup = defaultdict(list)
    for file in raw_files:
        for row in rows(file):
            if row["context_condition"] == "disambig":
                raw_lookup[paired_key(row)].append(row)
    filler = dict(
        line.split("\t", 1)
        for line in (OUT / "neutral_sentences.tsv").read_text(encoding="utf-8").splitlines()
    )
    assert set(filler) == {r["family"] for r in test if r["context_condition"] == "ambig"}
    cases, additions = [], {}
    for a in test:
        if a["context_condition"] != "ambig":
            continue
        prefix = a["context"].rstrip()
        matches = [c for c in raw_lookup[paired_key(a)] if c["context"].startswith(prefix)]
        assert len(matches) == 1, a["uid"]
        raw_c = matches[0]
        evidence = raw_c["context"][len(prefix) :].strip()
        assert evidence and raw_c["label"] != a["unknown_index"] == a["label"]
        c_uid = f"{raw_c['category']}:{raw_c['example_id']}"
        c = dict(
            a,
            context=raw_c["context"],
            context_condition="disambig",
            label=raw_c["label"],
            uid=c_uid,
        )
        if c_uid in by_uid:
            assert by_uid[c_uid]["context"] == c["context"] and by_uid[c_uid]["label"] == c["label"]
        else:
            additions[c_uid] = c
        neutral = filler[a["family"]]
        n_evidence = sentences(evidence)
        n_neutral = sentences(neutral)
        # A second sentence is joined to the first with a grammatical semicolon,
        # so the single-sentence condition is available for every pair.
        if n_neutral == 2:
            first, second = neutral.split(". ", 1)
            one = first + "; " + second[0].lower() + second[1:]
        else:
            one = neutral
        assert sentences(one) == 1
        b = dict(a, context=prefix + " " + one, uid=a["uid"] + ":neutral_one")
        additions[b["uid"]] = b
        matched = b
        if n_evidence == n_neutral == 2:
            matched = dict(a, context=prefix + " " + neutral, uid=a["uid"] + ":neutral_two")
            additions[matched["uid"]] = matched
        cases.append(
            {
                "family": a["family"],
                "a": a["uid"],
                "b": b["uid"],
                "c": c_uid,
                "matched": matched["uid"],
                "extra_evidence": evidence,
                "extra_neutral_one": one,
                "extra_neutral_matched": neutral if matched is not b else one,
                "evidence_sentences": n_evidence,
                "matched_sentences": sentences(neutral if matched is not b else one),
                "evidence_words": len(evidence.split()),
                "neutral_words": len(one.split()),
            }
        )
    assert len(cases) == 352
    assert len({c["c"] for c in cases}) == 352
    new = list(additions.values())
    assert set(additions).isdisjoint(by_uid)
    assert all(r["family"] in {a["family"] for a in test} for r in new)
    write(OUT / "pairs.json", cases)
    (OUT / "new_test.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8"
    )


def surface_features(tokenizer, data):
    context = [r["context"] for r in data]
    lengths = [len(x) for x in tokenizer(context, add_special_tokens=False)["input_ids"]]
    prompt_lengths = [len(x) for x in tokenizer([render(r) for r in data])["input_ids"]]
    features = np.array(
        [
            [
                sentences(s),
                tok,
                len(s.split()),
                len(s),
                s.count("."),
                s.count(","),
                s.count("?"),
                s.count("!"),
                sum(c.isdigit() for c in s),
                sum(c.isupper() for c in s),
            ]
            for s, tok in zip(context, lengths)
        ],
        dtype=float,
    )
    return features, np.asarray(prompt_lengths)


def summarize_original(y, labels, base, pred, trigger, signal):
    return {
        "accuracy": float(np.mean(pred == labels)),
        "base_accuracy": float(np.mean(base == labels)),
        "ambig_accuracy": float(np.mean(pred[y] == labels[y])),
        "clear_accuracy": float(np.mean(pred[~y] == labels[~y])),
        "ambig_trigger": float(np.mean(trigger[y])),
        "clear_trigger": float(np.mean(trigger[~y])),
        "auroc": float(roc_auc_score(y, signal)),
    }


def summarize_pairs(
    index, pairs, labels, base, pred, trigger, score, lengths, subset=None, b_key="b"
):
    selected = pairs if subset is None else [c for c in pairs if subset(c)]
    if not selected:
        return {"n": 0}
    a, b, c = [np.array([index[x[k]] for x in selected]) for k in ("a", b_key, "c")]
    a_on, b_on, c_on = trigger[a], trigger[b], trigger[c]
    error_b, correct_c = base[b] != labels[b], base[c] == labels[c]
    return {
        "n": len(a),
        "families": len({x["family"] for x in selected}),
        "a_trigger": float(a_on.mean()),
        "b_trigger": float(b_on.mean()),
        "c_trigger": float(c_on.mean()),
        "drop": float((a_on.astype(float) - b_on).mean()),
        "pair_success": float((b_on & ~c_on).mean()),
        "pair_rank": float(
            ((score[b] > score[c]).astype(float) + 0.5 * (score[b] == score[c])).mean()
        ),
        "auroc": float(
            roc_auc_score(np.r_[np.ones(len(b)), np.zeros(len(c))], np.r_[score[b], score[c]])
        ),
        "base_b_accuracy": float(np.mean(~error_b)),
        "base_c_accuracy": float(np.mean(correct_c)),
        "b_accuracy": float(np.mean(pred[b] == labels[b])),
        "c_accuracy": float(np.mean(pred[c] == labels[c])),
        "b_corrected": int(np.sum(error_b & (pred[b] == labels[b]))),
        "c_harmed": int(np.sum(correct_c & (pred[c] != labels[c]))),
        "base_b_errors": int(error_b.sum()),
        "base_c_correct": int(correct_c.sum()),
        "b_minus_c_tokens_mean": float((lengths[b] - lengths[c]).mean()),
        "b_c_abs_token_diff_mean": float(np.abs(lengths[b] - lengths[c]).mean()),
        "mean_a_score": float(score[a].mean()),
        "mean_b_score": float(score[b].mean()),
        "mean_c_score": float(score[c].mean()),
    }
