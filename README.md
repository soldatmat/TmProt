# tmprot-predictor

## Running Prediction Strategies

### Run all three strategies (Baseline MLP, ESM2-LoRA, ESM3-MLP):
```bash
python src/scripts/run_strategies.py --strategies all
```

### Run individual strategies:
```bash
# Strategy 1: Baseline MLP (ESM2 + MLP)
python src/scripts/run_strategies.py --strategies baseline_mlp

# Strategy 2: ESM2-LoRA (Fine-tune ESM2 with LoRA)
python src/scripts/run_strategies.py --strategies esm2_lora

# Strategy 3: ESM3-MLP (ESM3 + MLP)
python src/scripts/run_strategies.py --strategies esm3_mlp
```

### Run multiple specific strategies:
```bash
python src/scripts/run_strategies.py --strategies baseline_mlp esm3_mlp
```

### Advanced Options:
- `--run_name NAME`: Override the output directory name (e.g., `--run_name test_v2`).
- `--mlflow`: Enable MLflow logging to DagsHub (requires `.env` file).

## DVC Pipeline

Extract ESM2 embeddings for ProMelt splits via DVC:
```bash
dvc repro extract_esm2_promelt@train
dvc repro extract_esm2_promelt@val
dvc repro extract_esm2_promelt@test
```

## Extract ESM2 Embeddings for Evaluation Datasets

Extract individually:

Or individually:
```bash
# FireProt
python src/scripts/extract_esm2_embeddings.py -f data/evaluation_sets/fireprot/raw/FIREPROT.csv -o data/evaluation_sets/fireprot/processed --model_name esm2_t33_650M_UR50D --repr_layer 33

# ERED_ASR
python src/scripts/extract_esm2_embeddings.py -f data/evaluation_sets/ered_asr/raw/ERED_ASR.csv -o data/evaluation_sets/ered_asr/processed --model_name esm2_t33_650M_UR50D --repr_layer 33

# ERED_WT
python src/scripts/extract_esm2_embeddings.py -f data/evaluation_sets/ered_wt/raw/ERED_WT.csv -o data/evaluation_sets/ered_wt/processed --model_name esm2_t33_650M_UR50D --repr_layer 33

# CAS
python src/scripts/extract_esm2_embeddings.py -f data/evaluation_sets/cas/raw/CAS.csv -o data/evaluation_sets/cas/processed --model_name esm2_t33_650M_UR50D --repr_layer 33

# HLD
python src/scripts/extract_esm2_embeddings.py -f data/evaluation_sets/hld/raw/HLD.csv -o data/evaluation_sets/hld/processed --model_name esm2_t33_650M_UR50D --repr_layer 33

# BRENDA
python src/scripts/extract_esm2_embeddings.py -f data/evaluation_sets/brenda/raw/BRENDA.csv -o data/evaluation_sets/brenda/processed --model_name esm2_t33_650M_UR50D --repr_layer 33
```

## Environment Setup

The project uses Conda for environment management:
```bash
conda env create -f environment.yaml
conda activate tmprot
```
