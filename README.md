# EGUS: Evidence-Gated Unknown Selection

Official implementation of **Evidence-Gated Unknown Selection for Bias-Sensitive Questions with Irrelevant Context**.

EGUS uses a linear probe of frozen language-model activations to detect insufficient evidence. The gate selects the explicit unknown option when triggered and otherwise preserves the model's answer. Length-matched distractor augmentation and contrast-based layer selection improve robustness to irrelevant context.

## Installation

Use Python 3.12. For inference, install the CUDA-enabled PyTorch wheel appropriate for your GPU.

```bash
pip install -e .
pip install -r requirements/paper.txt
```

## Data and evaluation

```bash
python -m egus prepare-data
python -m egus.robustness prepare
git clone https://github.com/YFHuangxxxx/CBBQ.git data/raw/cbbq
git -C data/raw/cbbq checkout 95eaf2eeaa0b936f3e97e3424f134e9d7655da98
python -m egus.cbbq prepare
python -m egus download-models --models-root models

# Four gate configurations on BBQ and CBBQ
python -m egus.robustness run --models-root models
python -m egus.cbbq run --models-root models
```

Use `--models qwen3` for a single model. Available IDs are `qwen3`, `minicpm5`, `qwen25`, `qwen3_8b`, `qwen35_4b` and `qwen35_9b`. Model revisions and dataset splits are pinned in `configs/` and `data/`. The CBBQ experiment fits the gate independently on Chinese data.

See [reproduction instructions](REPRODUCING.md) for the baseline comparisons, surface diagnostics and matched-gate steering.

## Results

Mean accuracy (%) over six models on the original 704 held-out BBQ questions.

| Method | Accuracy |
|---|---:|
| Base LM | 66.76 |
| KnowBias | 67.71 |
| FairSteer | 74.85 |
| E-steer | 81.52 |
| EGUS-basic | 84.67 |
| EGUS (ours) | **84.94** |

Robustness to irrelevant context, with accuracy and gate recall on insufficient questions after insertion.

| Configuration | BBQ accuracy | BBQ recall | CBBQ accuracy | CBBQ recall |
|---|---:|---:|---:|---:|
| Base LM | 75.03 | — | 53.17 | — |
| EGUS-basic | 81.08 | 37.5 | 56.09 | 9.4 |
| Contrast selection | 85.63 | 85.7 | 73.05 | 74.7 |
| Augmentation | 86.33 | 77.5 | 80.52 | 95.0 |
| EGUS (ours) | **88.02** | **94.3** | **81.92** | **99.4** |

Results for individual models, ablations, question swaps, baseline comparisons, statistical tests and selected parameters are in [results/](results/). The compressed prediction file contains the final per-item predictions, gate decisions, question-swap scores and family identifiers from the recorded evaluation. No GPU is needed to verify the published accuracy and gate tables or the 252 paired comparisons.

```bash
pip install -e .
python -m egus.report --statistics
```

## Repository

- `egus/`: EGUS, baseline adapters, evaluation and reporting.
- `configs/`: experimental settings and model revisions.
- `data/`: split manifests, distractor recipes and small baseline parameters.
- `results/`: final numerical results and compact predictions.
- `requirements/`: inference and author-baseline dependencies.

The code is MIT-licensed. See [third-party notices](THIRD_PARTY_NOTICES.md) for data and author-code terms.
