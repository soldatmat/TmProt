# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

Create the conda environment from `environment.yaml`:
```bash
conda env create -f environment.yaml
conda activate tmprot
```

Install `python-dotenv` if running MLflow logging:
```bash
pip install python-dotenv
```

## Project Overview

**tmprot-predictor** is a Tm (melting temperature) prediction project that implements three strategies for predicting protein thermal stability:

1. **Baseline MLP** — ESM2 embeddings → sklearn MLPRegressor
2. **ESM2-LoRA** — ESM2 fine-tuned with LoRA adapters → regression head
3. **ESM3-MLP** — Pre-computed ESM3 embeddings → sklearn MLPRegressor

The project uses **DVC** for data pipeline management and **MLflow** for experiment tracking (via DagsHub).

## Architecture

### High-Level Flow

- **Data**: Raw protein sequences stored in CSVs (ProMelt training/test, 6 evaluation sets)
- **Embeddings**: ESM family models (ESM2, ESM3) extract sequence representations
- **Training**: Strategies train on ProMelt, evaluate on 6 independent datasets (FireProt, ERED_ASR, ERED_WT, CAS, HLD, BRENDA)
- **Metrics**: RMSE, MAE, R², Pearson/Spearman correlations computed per dataset and pooled across all 6

### Source Organization

```
src/
  strategies/        # Three prediction strategies (pluggable interface)
    baseline_mlp.py  # ESM2 + MLP (logs to MLflow, registers model)
    esm2_lora.py     # ESM2+LoRA + trainer (uses transformers Trainer, MLflow integration)
    esm3_mlp.py      # ESM3 + MLP (handles parquet/CSV embeddings)
    config.py        # StrategyConfig dataclass (shared config, use_mlflow flag)
  scripts/
    run_strategies.py        # Orchestrator: runs 1+ strategies, prints table, saves JSON
    extract_esm2_embeddings.py  # CLI: extract ESM2 embeddings for a CSV, split-aware
    compare_models.py        # CLI: compare all strategies on pooled eval datasets
  eval/
    metrics.py       # get_metrics() tuple; compute_metrics() dict (for transformers)
    io.py            # write_results() CSV; save_metrics_to_json()
    visualization.py # plot_model_scatter() 
  data/
    loading.py       # load_filtered_dataset() with NaN filtering
    tokenization.py  # ESM2 tokenizer setup, create_dataset() for transformers
    datasets.py      # Custom dataset classes
  models/
    lora.py          # PEFT LoRA setup, load_model() with checkpoint resume
  training/
    trainer.py       # transformers Trainer orchestration, MLflow logging
    configs.py       # ESMTrainerConfig (OmegaConf)
  utils/
    helpers.py       # set_seed(), get_save_dirs(), get_best_model()
```

### Key Design Patterns

- **Strategies as classes**: Each strategy (`BaselineMLPStrategy`, etc.) has a `.run()` method that returns `bool` and populates `.metrics` dict
- **Config object**: All three strategies accept a `StrategyConfig` with `use_mlflow` flag for optional MLflow logging
- **MLflow integration**: `--mlflow` flag in `run_strategies.py` loads `.env`, strategies log params + all metrics (per-dataset + combined) to parent run
- **DVC stages**: Parameterized foreach loops extract ESM2 embeddings for train/val/test splits; `dvc.yaml` is the source of truth for reproducibility

## Common Commands

### Run All Strategies

```bash
python src/scripts/run_strategies.py --strategies all
```

With MLflow logging (requires `.env` with DagsHub token):
```bash
python src/scripts/run_strategies.py --strategies all --mlflow
```

### Run Individual Strategy

```bash
# Baseline MLP
python src/scripts/run_strategies.py --strategies baseline_mlp

# ESM2-LoRA (trains from scratch or resumes from checkpoint)
python src/scripts/run_strategies.py --strategies esm2_lora

# ESM3-MLP
python src/scripts/run_strategies.py --strategies esm3_mlp
```

### Save to Custom Output Directory

```bash
python src/scripts/run_strategies.py --strategies baseline_mlp --run_name baseline_mlp_v2 --mlflow
```

Outputs → `models/baseline_mlp_v2/` (model, metrics, predictions CSVs, scatter plots).

### Extract ESM2 Embeddings via DVC

```bash
dvc repro extract_esm2_promelt@train
dvc repro extract_esm2_promelt@val
dvc repro extract_esm2_promelt@test
dvc repro extract_esm2_eval  # All 6 evaluation datasets
```

### Extract ESM2 Embeddings Manually

```bash
python src/scripts/extract_esm2_embeddings.py \
  -f data/promelt/processed/meltome_protherm_clusters.csv \
  -o data/promelt/processed \
  --model_name esm2_t33_650M_UR50D \
  --repr_layer 33 \
  --split train
```

### Compare All Models on Combined Test Set

```bash
python src/scripts/compare_models.py
# Output: combined_metrics.json with pooled eval set metrics for each strategy
```

## MLflow Configuration

Set up `.env` for MLflow tracking (DagsHub backend):

```bash
cp .env.example .env
# Edit .env with your DagsHub repo URL, username, and token
# Token: dagshub.com → Settings → Tokens
```

Running with `--mlflow` flag:
- Logs all hyperparams, metrics (per-dataset + combined), model artifacts (registered model), environment snapshot (`pip freeze`, `pyproject.toml`)
- Parent run only (no nested child runs) for clean DagsHub UI
- Model signature + input example auto-inferred for reproducibility

## Key Files to Know

- `dvc.yaml` — DVC pipeline stages; source of truth for embedding extraction parameters
- `params.yaml` — DVC hyperparameters (esm2.model_name, repr_layer, etc.)
- `conf/tracking/mlflow.yaml` — Placeholder (actual config from `.env`)
- `models/strategy_results.json` — Summary after `run_strategies.py` (run timestamps, success flags)
- `.gitignore` — `.env` is ignored; `mlruns/`, `predictions/`, large model artifacts are ignored; `.joblib` files ignored

## Testing

No formal test suite yet. Validation approach:
- Run `python src/scripts/run_strategies.py --strategies baseline_mlp` and verify metrics appear in summary table
- Check `models/baseline_mlp/*.json` files contain expected metric keys (RMSE, MAE, R2, PCC, SCC)
- MLflow: run with `--mlflow` and verify experiment appears at DagsHub URL with correct metrics

## Notes for Future Work

- **BaselineMLPStrategy** and **ESM3MLPStrategy** share ~80% logic (train_mlp, evaluate); could extract shared utility module to DRY up code
- **ESM2-LoRA** uses transformers Trainer; MLPs use sklearn — consider unified interface for model registration
- Environment setup: Python 3.10 pinned; PyTorch and CUDA via conda for compatibility
- GPU memory: fair-esm embedding extraction can be memory-intensive; use `--toks_per_batch` tuning if OOM
