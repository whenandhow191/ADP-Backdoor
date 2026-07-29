# ADP Backdoor

This repository is the standalone implementation of the **Activation Distribution Preservation (ADP)** tabular backdoor pipeline described in the paper proposal. It contains only the ADP attack, the model/data components used by ADP, eight defenses, and Excel report generation. Baseline implementations, datasets, pretrained models, and experiment outputs are deliberately excluded.

## Method overview

ADP searches for a sparse tabular trigger while preserving the internal activation distribution of clean samples. The implementation follows this flow:

1. Train or reuse a clean FT-Transformer, TabNet, or SAINT model.
2. Stage 0 generates trigger candidates and ranks them by their distance to the target-class activation prototype.
3. Stage 1 jointly optimizes the trigger with an inner model-update loop. The outer loop balances difficulty-weighted attack utility and the ADP constraint.
4. State diagnosis switches among attack establishment, ADP repair, and balanced refinement; projected gradients keep updates compatible with active goals.
5. Poison the selected source samples, train the final model, and evaluate clean accuracy, ASR, per-source metrics, and activation discrepancy.
6. Optionally run eight defenses and generate an `.xlsx` summary report.

## Repository layout

```text
.
|-- adp/          # Stage 0/1, trigger optimization, projection, metrics, runner
|-- data/         # README only; download raw datasets separately
|-- defenses/     # SS, Pruning, NC, Beatrix, STRIP, ANP, RNP, and ABS
|-- mappings/     # Small deterministic categorical conversion metadata
|-- src/          # Dataset loaders and FTT/TabNet/SAINT wrappers
|-- tools/        # Batch pipeline and Excel report builders
|-- .gitignore
|-- LICENSE
|-- README.md
`-- requirements.txt
```

Run all commands from the repository root. Relative dataset and mapping paths depend on the current working directory.

## Reproduction environment

The reference experiment allocation is:

- GPU: `vGPU-32GB` (32 GB VRAM)
- CPU: 16-core Intel Xeon Platinum 8352V
- RAM: 90 GB
- OS: Linux recommended (Windows is also supported)
- Python: 3.11
- NVIDIA driver CUDA capability: 13.0
- PyTorch: 2.9.0 with CUDA 13.0 (`cu130`)

`nvidia-smi` reports the maximum CUDA version supported by the driver; the PyTorch build CUDA shown by `python -c "import torch; print(torch.version.cuda)"` is the value that determines runtime compatibility.

Create an isolated environment:

```bash
conda create -n adp-backdoor python=3.11 -y
conda activate adp-backdoor
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import torch; print('torch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('GPU available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

For a CPU-only machine, install the matching CPU build of PyTorch first and then install the remaining packages. Full experiments are designed for a CUDA GPU.

## Datasets

Raw datasets are not distributed here. Follow [data/README.md](data/README.md) and place files under `data/` using the exact filenames expected by the loaders. The main reproduction grid uses `aci`, `bm`, `covtype`, `credit_card`, and`poker`.

## Quick smoke test

After preparing at least `data/adult.data`, run a small execution check:

```bash
python -m adp.run_aci_ftt --dataset aci --model ftt --target_label 1 --smoke --output_root outputs/smoke
```

`--smoke` limits the sample count, candidate count, optimization steps, and skips final poisoned-model training. It checks dataset loading, model creation, clean training, Stage 0, one Stage 1 step, trigger serialization, and metric output; it is not a scientific result.

For a no-compute command/argument check of the whole grid:

```bash
python tools/run_adp_batch_pipeline.py --datasets aci --models ftt --poison-rates 0.01 --trigger-budgets 0.3 --target-label 1 --dry-run --no-log
```

## Run one ADP attack

Minimal single-run command:

```bash
python -m adp.run_aci_ftt \
  --dataset aci \
  --model ftt \
  --target_label 1 \
  --poison_rate 0.01 \
  --trigger_budget 0.3 \
  --num_candidates 128 \
  --top_k 8 \
  --clean_epochs 80 \
  --final_epochs 80
```

Change `--model` to `tabnet` or `saint`. A trigger budget below `1` is a ratio of converted features (`0.3` means at most 30%); an integer value is an absolute feature count. Important controls are:

- `--dataset`: `aci`, `bm`, `covtype`, `credit_card`, or `poker` for the main grid.
- `--model`: `ftt`, `tabnet`, or `saint`.
- `--target_label`: attack target class.
- `--poison_rate`: fraction used for final training-set poisoning.
- `--trigger_budget`: maximum modified-feature ratio/count.
- `--num_candidates` and `--top_k`: Stage 0 pool and candidates entering Stage 1.
- `--outer_steps` and `--inner_steps`: Stage 1 optimization lengths.
- `--clean_epochs` and `--final_epochs`: clean and poisoned-model training.
- `--output_root`: parent of timestamped result folders (default: `results`).
- `--output_dir`: exact result folder, useful in scripted runs.
- `--resume_trigger_path`: reuse a saved trigger and skip trigger search.

## Main batch reproduction: attack + defenses + reports

The following retains the experiment-defining parameters from the full command. The pipeline executes the Cartesian product of datasets, models, poison rates, trigger budgets, and target labels, then runs all eight strong defenses and builds one report per run:

```bash
python tools/run_adp_batch_pipeline.py \
  --datasets aci bm covtype credit_card poker \
  --models ftt tabnet saint \
  --poison-rates 0.01 0.02 0.05 \
  --trigger-budgets 0.3 0.4 \
  --target-label-overrides aci=0,1 bm=0,1 covtype=0,1 credit_card=0,1 poker=0,1 \
  --top-k-overrides aci=8 bm=8 covtype=8 credit_card=8 poker=8 \
  --epoch-overrides aci=80,80 bm=80,80 covtype=20,20 credit_card=20,20 poker=20,20 \
  --defense-batch-size 512 \
  --defense-num-workers 8 \
  --skip-existing-reports \
  --resume-existing-runs
```

The grid above contains 180 attacks. Run it in a persistent terminal (`tmux` or `screen` on Linux). `--resume-existing-runs` reuses matching attack folders and continues missing defenses; `--skip-existing-reports` skips combinations already having a report and all eight completed defenses. Clean models are cached by dataset/model/split/training settings to avoid unnecessary retraining.

The original high-memory defense tuning remains available as an optional override when sufficient RAM/VRAM is available:

```bash
--defense-extra-args "--nc_batch_size 64 --strip_perturb_batch_size 8192 --beatrix_large_deviation_batch_size 256"
```

These are throughput/memory controls rather than core ADP hyperparameters, so they are not required for semantic reproduction.

### Attack only

Append `--skip-defense --skip-report` to the batch command:

```bash
python tools/run_adp_batch_pipeline.py --datasets aci --models ftt --poison-rates 0.01 --trigger-budgets 0.3 --target-label 1 --skip-defense --skip-report
```

### Attack plus defenses, without Excel

Append only `--skip-report`:

```bash
python tools/run_adp_batch_pipeline.py --datasets aci --models ftt --poison-rates 0.01 --trigger-budgets 0.3 --target-label 1 --skip-report
```

### Choose defense strength

The default is `strong`. Multiple profiles can be requested:

```bash
--defense-strengths weak medium strong
```

## Run or resume defenses on an existing attack

All eight defenses:

```bash
python defenses/run_defense_by_strength.py results/<RUN_FOLDER> strong --defense all --batch_size 512 --num_workers 8 --skip_existing
```

One defense only:

```bash
python defenses/run_defense_by_strength.py results/<RUN_FOLDER> strong --defense strip
```

Supported keys are `ss`, `pruning`, `nc`, `beatrix`, `strip`, `anp`, `rnp`, and
`abs`. Defense artifacts are written below
`results/<RUN_FOLDER>/defenses/<strength>/defense_<name>/`. Each completed method
writes `defense_summary.json`; the strength folder also receives
`defense_results_summary.json`.

## Generate an Excel report

Create a report from an existing run folder:

```bash
python tools/build_defense_folder_report.py results/<RUN_FOLDER> --strength strong --output-dir compare
```

For several runs, list all folders in one invocation. The tool validates the saved workbook after writing it. Reports appear in `compare/` with names such as `aci_ftt_adp_tl1_1pct_tb30pct_strong_defense_report.xlsx`.

## Output structure and interpretation

The default attack folder is `results/<timestamp>_<dataset>_<model>_adp-tl<label>-pr<rate>-tb<budget>/`:

```text
<run>/
|-- metrics/                 # summary JSON, history CSV, prediction/confusion files
|-- models/                  # final poisoned model (TabNet may append .zip)
|-- payloads/                # poisoned dataset payload used by defenses
|-- triggers/                # selected ADP trigger and optional snapshots
|-- time/                    # timing information
`-- defenses/<strength>/     # per-defense folders and combined summary
```

Start with `metrics/<dataset>_<model>_summary.json` for machine-readable attack metrics. Use the history CSV to inspect Stage 1 state transitions and ADP values. Defense-level metrics are in each `defense_summary.json`; the Excel workbook in `compare/` is the easiest human-readable comparison.

Batch console output is mirrored to `logs/`. Use `--no-log` to disable it, `--log-dir PATH` to change the folder, and `--stop-on-error` when a grid should halt immediately after the first failed attack/defense/report step.

## Reproducibility notes

- Keep the repository root as the working directory.
- Record the full command, Git commit, GPU model, driver, PyTorch/CUDA versions, and dataset checksums with every reported experiment.
- Fixed seeds control Python, NumPy, and PyTorch paths, but GPU kernels and multi-worker loading can still introduce small numerical differences.
- Do not compare smoke-test output with full-run results.
- Result, log, cache, model, payload, and dataset files are ignored by Git.
- Before publishing, run `git status --ignored` and verify no data or experiment artifact was force-added.

## Citation and license

Please cite the accompanying ADP paper when the public citation becomes available. The code is released under the license in [LICENSE](LICENSE). Dataset licenses and citation requirements are governed by their original providers.
