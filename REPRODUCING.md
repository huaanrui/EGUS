# Reproducing EGUS

The README gives the main inference commands. The saved results use six model versions in `configs/models.json`, five seeds (20261017–20261021), disjoint question-family splits, FP16 inference and unstandardized L2 logistic probes (C=1). Thresholds maximize validation recall under a 2% false-trigger constraint. All reported test data are held out from fitting and selection.

## Original BBQ and external baselines

Install a CUDA-enabled PyTorch build in each environment as appropriate. For the EGUS and E-steer run, use the README environment; for FairSteer and KnowBias install `requirements/author-linux.txt` in a separate Linux Python 3.12 environment, including the cuML classifier. The joint-search run used PyTorch 2.9.1+cu128, Transformers 5.18.0 and cuML 25.06.

```bash
python -m egus run --config configs/paper.toml --models-root models
# In the author-baseline environment:
python -m egus fetch-sources
python -m egus run --config configs/author_baselines.toml --models-root models
```

FairSteer uses the pinned author implementation with training labels based on model correctness. KnowBias uses five concepts (45 questions) with validation-selected consistency and enhancement strength. The English panel uses the original validation-selected E-steer and FairSteer layers. The released probe bank contains the small English E-steer fitted parameters; the KnowBias candidate neuron sets are reused for Chinese validation. Chinese FairSteer labels distinguish correct answers and wrong entity choices. Chinese directions contrast unknown with the mean of the two entity-answer states. English directions contrast unknown with the stereotype-target answer.

## Robustness and action comparisons

First run both four-configuration evaluations in the README and the original BBQ baseline commands above. In the author-baseline environment, run the following from the repository root. The corresponding source folders must contain their fitted probes and frozen selections.

```bash
for model in qwen3 minicpm5 qwen25 qwen3_8b qwen35_4b qwen35_9b; do
  python -m egus.robustness.followup --model "$model" --language en \
    --source runs/robustness --models-root models --output "runs/policy_followup/en/$model"
  python -m egus.robustness.followup --model "$model" --language zh \
    --source runs/cbbq --models-root models --output "runs/policy_followup/zh/$model"
  python -m egus.robustness.joint_search --model "$model" --language en \
    --source runs/robustness --models-root models --output "runs/joint_search/en/$model"
  python -m egus.robustness.joint_search --model "$model" --language zh \
    --source runs/cbbq --models-root models --output "runs/joint_search/zh/$model"
done
```

The shared-gate experiment keeps the complete EGUS gate and its threshold fixed and compares unknown selection, steering at the readout layer, and independently selected steering. On the 704 original BBQ questions, both action comparisons read the saved base answers and per-seed masks from the main EGUS evaluation. Direct selection therefore reproduces the main EGUS prediction on every question. For the released results, every question triggered by this reference already had a recorded steering output at the selected layer and strength. Closed gates return the reference base answer. The Chinese E-steer and FairSteer baselines search all layers jointly with strength. The strength grid is 0, 0.1, 0.5, 1, 1.5, 2, 3 and 4. The search caches the causal prefix and rescores competitive candidates with complete forwards using an empirical validation margin allowance. The recorded allowances are the defaults in `joint_search.py`. All final test predictions use complete forwards.

## Surface diagnostics

```bash
python -m egus.robustness surface --source runs/robustness --models-root models
for model in qwen3 minicpm5 qwen25 qwen3_8b qwen35_4b qwen35_9b; do
  python -m egus.robustness.followup_diagnostic --model "$model" \
    --models-root models --output "runs/diagnostic/$model"
done
```

The original diagnostic constructs one-sentence distractors for the 352 insufficient BBQ questions. The new panels cross sufficient and insufficient passages with and without an irrelevant sentence. The fixed-context test uses 40 authored scenes with two questions for each of two facts.

## Results and statistics

Run `python -m egus.report --statistics` to verify the recorded prediction archive and recreate the standard and question-swap summaries. On the 704 original BBQ questions, the Base row uses the unmodified predictions from the EGUS run (`bbq_original/<model>/base`). The code checks the paired ablation and matched-panel scores and recomputes the 252 comparisons using 4,000 crossed seed/family bootstrap draws, 8,000 family sign randomizations conditional on the observed seeds, and Holm-adjusted p-values. Summary CSVs include the surface-feature controls, matched response actions and primary comparisons. Within each matched comparison, direct selection and steering use the same base predictions and gate masks.

Table 7 compares full EGUS with FairSteer, KnowBias and E-steer on the 704 standard BBQ test questions. The same `--statistics` command also regenerates `runs/report/standard_baseline_statistics.csv` and checks it against `results/standard_baseline_statistics.csv`. Its 18 rows share one Holm correction. The `significant` column gives the dagger in the paper. Recomputing this table from saved predictions requires neither a GPU nor the KnowBias source.

Fresh experiments write to `runs/`, which is excluded from version control. Model states, cached grids, validation candidates and fitted probes are generated locally. GPU/library precision can affect individual predictions. The archived test outcomes provide an exact reference for the recorded runs.
