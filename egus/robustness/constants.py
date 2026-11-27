"""Shared paths and configuration identifiers."""

from egus.config import ROOT

PANEL = ROOT / "data/robustness"
DATA = ROOT / "data/prepared"
DEFAULT_OUTPUT = ROOT / "runs/robustness"
RECORDED = DEFAULT_OUTPUT
MODELS = ("qwen3", "minicpm5", "qwen25", "qwen3_8b", "qwen35_4b", "qwen35_9b")
METHODS = ("original_original", "original_contrast", "augmented_original", "augmented_contrast")
SEEDS = tuple(range(20261017, 20261022))
