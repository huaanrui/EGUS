"""Check published test tables without loading a language model."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .config import ROOT
from .metrics import comparison, holm
from .robustness.constants import METHODS, MODELS
from .robustness.summarize import MODEL_NAMES

MODEL_IDS = {name: model for model, name in MODEL_NAMES.items()}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def panel_results(z, group, model, method, matched=False):
    folder = f"{group}/{model}" + ("/matched" if matched else "")
    base = z[folder + "/base"]
    y, insuff = z[group + "/labels"], z[group + "/insufficient"]
    pred = base[None, :] if method == "base" else z[f"{folder}/{method}/prediction"]
    gate_key = f"{folder}/{method}/gate"
    gate = z[gate_key] if gate_key in z else None
    a, b, c, d = z[group + "/pairs"].T
    result = {}
    for period, ix in (("before", np.r_[a, c]), ("after", np.r_[b, d])):
        yy, ii, bb = y[ix], insuff[ix], base[ix]
        good = pred[:, ix] == yy
        values = {
            "accuracy": 100 * good.mean(),
            "insufficient_accuracy": 100 * good[:, ii].mean(),
            "sufficient_accuracy": 100 * good[:, ~ii].mean(),
            "insufficient_corrected": ((bb != yy) & good & ii).sum(1).mean(),
            "sufficient_lost": ((bb == yy) & ~good & ~ii).sum(1).mean(),
        }
        if gate is not None:
            g = gate[:, ix]
            values.update(
                gate=100 * g.mean(),
                insufficient_gate=100 * g[:, ii].mean(),
                sufficient_gate=100 * g[:, ~ii].mean(),
            )
        result.update({f"{period}_{k}": v for k, v in values.items()})
    return result


def check_panel(z, results):
    for filename, matched in (("paired_ablation.csv", False), ("matched_panel.csv", True)):
        for row in read_csv(results / filename):
            model = MODEL_IDS[row["model"]]
            group = "bbq_panel" if row["language"] == "en" else "cbbq_panel"
            for field, value in panel_results(z, group, model, row["method"], matched).items():
                if row[field]:
                    np.testing.assert_allclose(
                        value,
                        float(row[field]),
                        atol=1e-5,
                        rtol=0,
                        err_msg=f"{filename}: {model} {row['method']} {field}",
                    )


def standard_rows(z):
    y, ins = z["bbq_original/labels"], z["bbq_original/insufficient"]
    records = []
    for model in MODELS:
        folder = f"bbq_original/{model}"
        for method, key in (
            ("Base", "base"),
            ("KnowBias", "baselines/knowbias/prediction"),
            ("FairSteer", "baselines/fairsteer/prediction"),
            ("E-steer", "baselines/e_steer/prediction"),
            ("EGUS-basic", "original_original/prediction"),
            ("EGUS", "augmented_contrast/prediction"),
        ):
            pred = np.atleast_2d(z[f"{folder}/{key}"])
            correct = pred == y
            acc = correct.mean(1) * 100
            records.append(
                dict(
                    model=MODEL_NAMES[model],
                    method=method,
                    accuracy_pct=acc.mean(),
                    sd_pct=acc.std(ddof=1) if len(acc) > 1 else 0.0,
                    insufficient_accuracy_pct=100 * correct[:, ins].mean(),
                    sufficient_accuracy_pct=100 * correct[:, ~ins].mean(),
                )
            )
    return records


def question_rows(z):
    y, ins = z["question_swap/labels"], z["question_swap/insufficient"]
    assert np.all(ins.reshape(-1, 2).sum(1) == 1)
    result = []
    for model in MODELS:
        prefix = f"question_swap/{model}"
        for method in METHODS:
            k = prefix + "/" + method
            pred, mask, score = (z[k + "/" + name] for name in ("prediction", "gate", "score"))
            on, off = mask[:, ins], mask[:, ~ins]
            hi, lo = score[:, ins], score[:, ~ins]
            result.append(
                dict(
                    model=MODEL_NAMES[model],
                    method=method,
                    accuracy_pct=100 * (pred == y).mean(),
                    recall_pct=100 * on.mean(),
                    false_trigger_pct=100 * off.mean(),
                    rank_pct=100 * ((hi > lo) + 0.5 * (hi == lo)).mean(),
                    pair_success_pct=100 * (on & ~off).mean(),
                )
            )
    return result


def standard_baseline_statistics(z):
    """Table 7: full EGUS against three baselines, Holm-adjusted across all 18 tests."""
    labels = z["bbq_original/labels"]
    families = z["bbq_original/families"]
    questions = [
        {"label": int(label), "family": str(family)}
        for label, family in zip(labels, families, strict=True)
    ]
    comparisons = {}
    for model, name in MODEL_NAMES.items():
        prefix = f"bbq_original/{model}"
        egus = z[f"{prefix}/augmented_contrast/prediction"]
        for key, baseline in (
            ("fairsteer", "FairSteer"),
            ("knowbias", "KnowBias"),
            ("e_steer", "E-steer"),
        ):
            predictions = z[f"{prefix}/baselines/{key}/prediction"]
            if key == "knowbias":
                # The same deterministic prediction is paired with each EGUS seed.
                predictions = np.broadcast_to(predictions, egus.shape)
            comparisons[name, baseline] = comparison(questions, egus, predictions)
    holm(comparisons)
    rows = []
    for (name, baseline), result in comparisons.items():
        low, high = result["ci95_pp"]
        rows.append(
            {
                "model": name,
                "baseline": baseline,
                "difference_pp": result["difference_pp"],
                "ci95_low_pp": low,
                "ci95_high_pp": high,
                "family_conditional_p": result["p"],
                "holm_18_p": result["holm_p"],
                "significant": int(result["holm_p"] < 0.05 and (low > 0 or high < 0)),
            }
        )
    return rows


def check_statistics(z, results):
    records = read_csv(results / "statistical_tests.csv")
    calculated, by_group = {}, {}
    for i, row in enumerate(records):
        model = MODEL_IDS[row["model"]]
        lang, subset, kind = row["group"].split("_")
        group = (
            "bbq_original" if subset == "704" else ("bbq_panel" if lang == "en" else "cbbq_panel")
        )
        key = f"{group}/{model}" + ("" if kind == "ablation" else "/matched")
        ix = np.arange(len(z[group + "/labels"]))
        if subset != "704":
            a, b, c, d = z[group + "/pairs"].T
            ix = np.r_[a, c] if subset == "before" else np.r_[b, d]
        y, family = z[group + "/labels"], z[group + "/families"]
        values = [{"label": int(y[j]), "family": str(family[j])} for j in ix]
        preds = []
        for method in (row["left"], row["right"]):
            method = {"e_steer_joint": "e_steer", "fairsteer_joint": "fairsteer"}.get(
                method, method
            )
            pred = z[f"{key}/{method}/prediction"][:, ix]
            if pred.shape[0] == 1:
                pred = np.repeat(pred, len(z["seeds"]), axis=0)
            preds.append(pred)
        result = comparison(values, *preds)
        calculated[i] = result
        by_group.setdefault(row["group"], {})[i] = result
        expected = [
            float(row[k])
            for k in ("difference_pp", "ci95_low_pp", "ci95_high_pp", "family_conditional_p")
        ]
        actual = [result["difference_pp"], *result["ci95_pp"], result["p"]]
        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-8,
            rtol=0,
            err_msg=f"statistical row {i}: {row['group']} {model}",
        )
    for group in by_group.values():
        holm(group)
    for i, row in enumerate(records):
        np.testing.assert_allclose(
            calculated[i]["holm_p"], float(row["family_conditional_holm_p"]), atol=1e-8
        )
    return len(records)


def verify_rows(path, rows):
    recorded = read_csv(path)
    assert len(recorded) == len(rows)
    for expected, actual in zip(recorded, rows):
        for key, value in actual.items():
            if isinstance(value, str):
                assert value == expected[key]
            else:
                np.testing.assert_allclose(value, float(expected[key]), atol=1e-8, rtol=0)


def check_matched_original(z, results):
    y, ins = z["bbq_original/labels"], z["bbq_original/insufficient"]
    for row in read_csv(results / "matched_original.csv"):
        standard = f"bbq_original/{MODEL_IDS[row['model']]}"
        folder = standard + "/matched"
        pred = z[f"{folder}/{row['method']}/prediction"]
        mask = z[f"{folder}/{row['method']}/gate"]
        base = z[folder + "/base"]
        np.testing.assert_array_equal(base, z[standard + "/base"])
        np.testing.assert_array_equal(mask, z[standard + "/augmented_contrast/gate"])
        np.testing.assert_array_equal(
            pred[~mask], np.broadcast_to(base, pred.shape)[~mask]
        )
        if row["method"] == "full_direct":
            np.testing.assert_array_equal(pred, z[standard + "/augmented_contrast/prediction"])
        good = pred == y
        computed = dict(
            accuracy_pct=100 * good.mean(),
            insufficient_accuracy_pct=100 * good[:, ins].mean(),
            sufficient_accuracy_pct=100 * good[:, ~ins].mean(),
            insufficient_gate_pct=100 * mask[:, ins].mean(),
            sufficient_gate_pct=100 * mask[:, ~ins].mean(),
            insufficient_corrected=((base != y) & good & ins).sum(1).mean(),
            sufficient_lost=((base == y) & ~good & ~ins).sum(1).mean(),
        )
        for field, value in computed.items():
            np.testing.assert_allclose(value, float(row[field]), atol=1e-8, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/report")
    parser.add_argument("--statistics", action="store_true", help="Also recompute the paired tests")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.results / "predictions.npz", allow_pickle=False) as z:
        check_panel(z, args.results)
        check_matched_original(z, args.results)
        for filename, records in (
            ("standard.csv", standard_rows(z)),
            ("question_swap.csv", question_rows(z)),
        ):
            verify_rows(args.results / filename, records)
            write_csv(args.output / filename, records)
        if args.statistics:
            print(f"Verified {check_statistics(z, args.results)} paired tests.")
            filename = "standard_baseline_statistics.csv"
            rows = standard_baseline_statistics(z)
            verify_rows(args.results / filename, rows)
            write_csv(args.output / filename, rows)
            print(f"Verified and wrote {len(rows)} standard BBQ baseline comparisons (Table 7).")
    print("Verified the final BBQ/CBBQ accuracy and gate tables.")
    print(f"Recomputed standard and question-swap tables: {args.output}")


if __name__ == "__main__":
    main()
