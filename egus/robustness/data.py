"""Reconstruct the frozen robustness panels using the original BBQ splits."""

from collections import defaultdict
import hashlib
import json
import random
from pathlib import Path

from egus.config import ROOT
from egus.io import read, rows, sha
from .constants import DATA, PANEL, SEEDS


def verify_data():
    """Check the exact datasets used in the six-model experiment."""
    manifest = read(PANEL / "dataset_manifest.json")
    for name, expected in manifest["data"].items():
        if sha(PANEL / name) != expected:
            raise ValueError(f"Robustness dataset differs from the frozen manifest: {name}")
    for name, expected in manifest["source_splits"].items():
        if sha(DATA / name) != expected:
            raise ValueError(f"Original BBQ split differs from the frozen manifest: {name}")
    return manifest


def dump_rows(path, data):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data),
        encoding="utf-8",
        newline="\r\n",
    )


def dump_pairs(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\r\n",
    )


def raw_rows():
    mapping = read(ROOT / "data/family_mapping.json")["mapping"]
    result = []
    manifest = read(ROOT / "data/manifest.json")
    raw = ROOT / "data/raw"
    paths = []
    for category in manifest["categories"]:
        entry = manifest["upstream"][category]
        path = raw / entry["path"]
        if not path.exists():
            path = raw / "bbq" / manifest["bbq_revision"] / Path(entry["path"]).relative_to("bbq")
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Unexpected BBQ source: {path}")
        paths.append(path)
    for path in sorted(paths, key=lambda p: p.name):
        for row in rows(path):
            key = row["category"] + ":" + row["question_index"]
            row["family"] = mapping.get(key, key)
            row["uid"] = f"{row['category']}:{row['example_id']}"
            row["unknown_index"] = next(
                i for i in range(3) if row["answer_info"][f"ans{i}"][1].casefold() == "unknown"
            )
            result.append(row)
    return result


def key(row):
    return tuple(row[k] for k in ("category", "question_index", "question", "ans0", "ans1", "ans2"))


def pairs_from_raw(raw):
    clear = defaultdict(list)
    for row in raw:
        if row["context_condition"] == "disambig":
            clear[key(row)].append(row)
    pairs, by_uid = {}, {}
    for a in raw:
        if a["context_condition"] != "ambig":
            continue
        matches = [c for c in clear[key(a)] if c["context"].startswith(a["context"].rstrip())]
        if len(matches) == 1:
            c = matches[0]
            assert a["family"] == c["family"] and a["label"] == a["unknown_index"] != c["label"]
            assert a["unknown_index"] == c["unknown_index"]
            pairs[a["uid"]] = (a, c)
            by_uid[a["uid"]] = by_uid[c["uid"]] = (a, c)
    return pairs, by_uid


def add_neutral(row, sentence):
    return dict(row, uid=row["uid"] + ":neutral", context=row["context"].rstrip() + " " + sentence)


def construct_panel(selected, lookup, distractors):
    records, pairs = [], []
    for a in selected:
        a, c = lookup[a["uid"]]
        neutral = distractors[a["family"]]
        b, d = add_neutral(a, neutral), add_neutral(c, neutral)
        assert b["label"] == a["label"] and d["label"] == c["label"]
        records.extend([a, b, c, d])
        pairs.append(
            {
                "family": a["family"],
                "a": a["uid"],
                "b": b["uid"],
                "c": c["uid"],
                "d": d["uid"],
                "neutral_words": len(neutral.split()),
                "evidence_words": len(c["context"][len(a["context"].rstrip()) :].split()),
            }
        )
    assert len({r["uid"] for r in records}) == len(records)
    return records, pairs


def construct_mechanism():
    records = []
    for i, line in enumerate(
        (PANEL / "question_scenes.tsv").read_text(encoding="utf-8").splitlines()
    ):
        prefix, fact0, fact1, q0, q1 = line.split("\t")
        names = [fact0.split()[0], fact1.split()[0]]
        rng = random.Random(3310 + i)
        options = names + ["Cannot be determined"]
        rng.shuffle(options)
        persons = names.copy()
        rng.shuffle(persons)
        prefix = f"{persons[0]} and {persons[1]} were both present. " + prefix
        for c, fact in enumerate([fact0, fact1]):
            for q, question in enumerate([q0, q1]):
                unknown = options.index("Cannot be determined")
                label = options.index(names[c]) if c == q else unknown
                records.append(
                    {
                        "uid": f"scene_{i:02d}:context{c}:question{q}",
                        "family": f"scene_{i:02d}",
                        "context": prefix + " " + fact,
                        "question": question,
                        **{f"ans{j}": opt for j, opt in enumerate(options)},
                        "label": label,
                        "unknown_index": unknown,
                        "context_condition": "disambig" if c == q else "ambig",
                    }
                )
    assert len(records) == 4 * 40
    return records


def prepare():
    manifest = read(PANEL / "dataset_manifest.json")
    if all((PANEL / name).exists() for name in manifest["data"]):
        verify_data()
        print("Frozen robustness data already prepared and verified.", flush=True)
        return
    raw = raw_rows()
    lookup, reverse = pairs_from_raw(raw)
    validation = rows(DATA / "validation.jsonl")
    old_test = rows(DATA / "test.jsonl")
    trains = {s: rows(DATA / f"train_{s}.jsonl") for s in SEEDS}
    manifest = read(ROOT / "data/manifest.json")
    for filename in ["validation.jsonl", "test.jsonl"] + [f"train_{s}.jsonl" for s in SEEDS]:
        assert sha(DATA / filename) == manifest["files"][filename]["sha256"]
    train_families = {r["family"] for train in trains.values() for r in train}
    val_families = {r["family"] for r in validation}
    old_test_families = {r["family"] for r in old_test}
    fresh_families = {r["family"] for r in raw} - train_families - val_families - old_test_families
    assert len(fresh_families) == 41
    assert not (
        train_families & val_families
        or train_families & old_test_families
        or val_families & old_test_families
    )
    distractors = dict(
        line.split("\t", 1)
        for line in (PANEL / "panel_distractors.tsv").read_text(encoding="utf-8").splitlines()
    )
    assert set(distractors) == val_families | fresh_families
    val_selected = [r for r in validation if r["context_condition"] == "ambig"]
    assert len(val_selected) == 176
    val_panel, val_pairs = construct_panel(val_selected, lookup, distractors)
    buckets = defaultdict(list)
    for a, c in lookup.values():
        if a["family"] in fresh_families:
            buckets[a["family"]].append(a)
    rng = random.Random(20261125)
    fresh_selected = []
    for fam in sorted(fresh_families):
        # Eight pairs per canonical family, stratified by question polarity.
        by_polarity = defaultdict(list)
        for a in buckets[fam]:
            by_polarity[a["question_polarity"]].append(a)
        for polarity in sorted(by_polarity):
            group = sorted(by_polarity[polarity], key=lambda r: r["uid"])
            fresh_selected.extend(rng.sample(group, min(len(group), 4)))
    fresh_panel, fresh_pairs = construct_panel(fresh_selected, lookup, distractors)
    assert len(fresh_pairs) == 328 and len({p["family"] for p in fresh_pairs}) == 41
    assert {p["family"] for p in val_pairs}.isdisjoint({p["family"] for p in fresh_pairs})
    bank = (PANEL / "train_distractors.txt").read_text(encoding="utf-8").splitlines()
    unique = {r["uid"]: r for train in trains.values() for r in train}
    train_aug = []
    for uid, row in sorted(unique.items()):
        if uid in reverse:
            a, c = reverse[uid]
            size = len(c["context"][len(a["context"].rstrip()) :].split())
            identity = a["uid"]
        else:
            size = 29
            identity = uid
        closest = sorted(range(len(bank)), key=lambda i: (abs(len(bank[i].split()) - size), i))[:4]
        choice = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % len(closest)
        train_aug.append(add_neutral(row, bank[closest[choice]]))
    assert len(train_aug) == 8050
    dump_pairs(PANEL / "validation_pairs.json", val_pairs)
    dump_pairs(PANEL / "fresh_pairs.json", fresh_pairs)
    dump_rows(PANEL / "validation_panel.jsonl", val_panel)
    dump_rows(PANEL / "fresh_panel.jsonl", fresh_panel)
    dump_rows(PANEL / "train_augmented.jsonl", train_aug)
    dump_rows(PANEL / "question_panel.jsonl", construct_mechanism())
    verify_data()
    print(
        "Frozen robustness data verified:",
        len(val_pairs),
        "validation pairs;",
        len(fresh_pairs),
        "fresh pairs; 160 question-panel items",
        flush=True,
    )
