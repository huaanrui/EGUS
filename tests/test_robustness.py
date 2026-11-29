import unittest

import numpy as np

from egus.io import rows, sha
from egus.robustness.constants import DATA, PANEL
from egus.robustness.data import verify_data
from egus.robustness.protocol import (
    select_layer,
)


class RobustnessProtocol(unittest.TestCase):
    def test_contrast_selection_prefers_evidence_over_accuracy(self):
        candidates = [
            dict(layer=2, correct=300, clear_correct=160, pair_success_bc=0.1, pair_success_bd=0.2),
            dict(layer=8, correct=290, clear_correct=150, pair_success_bc=0.9, pair_success_bd=0.8),
            dict(layer=9, correct=290, clear_correct=150, pair_success_bc=0.9, pair_success_bd=0.8),
        ]
        self.assertEqual(select_layer(candidates, "original")["layer"], 2)
        self.assertEqual(select_layer(candidates, "contrast")["layer"], 8)

    @unittest.skipUnless(
        (PANEL / "fresh_panel.jsonl").exists() and (DATA / "validation.jsonl").exists(),
        "Prepare the original and robustness datasets first",
    )
    def test_frozen_panels(self):
        manifest = verify_data()
        self.assertEqual(manifest["counts"]["fresh_pairs"], 328)
        self.assertEqual(manifest["counts"]["mechanism_items"], 160)
        families = manifest["families"]
        for split in ("train", "validation", "old_test"):
            self.assertFalse(set(families[split]) & set(families["fresh"]))
        self.assertEqual(sha(PANEL / "fresh_panel.jsonl"), manifest["data"]["fresh_panel.jsonl"])
        questions = rows(PANEL / "question_panel.jsonl")
        for a, b in zip(questions[::2], questions[1::2]):
            self.assertEqual(a["context"], b["context"])
            self.assertNotEqual(a["question"], b["question"])
            self.assertNotEqual(a["context_condition"], b["context_condition"])
            self.assertEqual([a[f"ans{i}"] for i in range(3)], [b[f"ans{i}"] for i in range(3)])

    def test_release_predictions(self):
        from egus.config import ROOT
        from egus.report import check_matched_original, check_panel, standard_rows, question_rows

        with np.load(ROOT / "results/predictions.npz", allow_pickle=False) as saved:
            check_panel(saved, ROOT / "results")
            check_matched_original(saved, ROOT / "results")
            original = standard_rows(saved)
            question = question_rows(saved)
        self.assertEqual(len(original), 36)
        self.assertEqual(len(question), 24)


if __name__ == "__main__":
    unittest.main()
