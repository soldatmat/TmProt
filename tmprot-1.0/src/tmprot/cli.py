import time
import csv
import click
import torch
import os
import sys
from pathlib import Path

# Add parent src directory to path for isolated tmprot-1.0 package
sys.path.insert(0, str(Path(__file__).parent.parent))

from tmprot.helpers import load_model, parse_fasta_file
import transformers

transformers.logging.set_verbosity_error()

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "esm2_t33_650M_UR50D"
CURRENT_DIR = Path(__file__).parent
PATH_MODEL = CURRENT_DIR / "model"
VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


@click.command()
@click.option(
    "--input",
    "-i",
    required=True,
    type=click.Path(exists=True),
    help="FASTA file with protein sequences to predict Tm for",
)
@click.option(
    "--outdir",
    "-o",
    required=False,
    type=click.Path(),
    help="Directory to save predictions as CSV",
)
@click.option(
    "--threshold",
    "-t",
    type=float,
    default=60.0,
    help="Thermostability threshold in °C (default: 60.0)",
)
@click.option(
    "--delimiter",
    "-d",
    default="\t",
    help="CSV delimiter (default: tab)",
)
def predict(input: str, outdir: str = None, threshold: float = 60.0, delimiter: str = "\t"):
    """
    Predict protein thermostability (Tm) from FASTA sequences.

    Input: FASTA file with protein sequences
    Output: CSV with Rank, ID, Predicted Tm, Thermostable (Yes/No)
    """
    start_time = time.time()

    click.echo("Loading model...")
    model, tokenizer = load_model(MODEL_NAME, PATH_MODEL, DEVICE)
    model.eval()

    click.echo(f"Parsing FASTA file: {input}")
    try:
        records = parse_fasta_file(input)
    except Exception as e:
        click.echo(f"Error parsing FASTA: {e}", err=True)
        raise click.Abort()

    if not records:
        click.echo("No valid sequences found in FASTA file.", err=True)
        raise click.Abort()

    click.echo(f"Found {len(records)} sequence(s)")

    results = []
    for i, record in enumerate(records, 1):
        seq = record["sequence"].upper()

        if len(seq) < 20:
            click.echo(f"⚠ Sequence '{record['id']}' too short (<20 AA), skipping", err=True)
            continue
        if len(seq) > 2000:
            click.echo(f"⚠ Sequence '{record['id']}' too long (>2000 AA), skipping", err=True)
            continue

        if not set(seq).issubset(VALID_AMINO_ACIDS):
            invalid = "".join(set(seq) - VALID_AMINO_ACIDS)
            click.echo(f"⚠ Sequence '{record['id']}' has invalid chars: {invalid}, skipping", err=True)
            continue

        inputs = tokenizer(
            seq, return_tensors="pt", max_length=512, truncation=True, padding=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            prediction = outputs.logits.squeeze().item()

        thermostable = "Yes" if prediction > threshold else "No"
        click.echo(f"  [{i}] {record['id']}: {prediction:.2f}°C → {thermostable}")
        results.append({
            "id": record["id"],
            "tm": round(prediction, 2),
            "thermostable": thermostable
        })

    results_sorted = sorted(results, key=lambda x: x["tm"], reverse=True)
    elapsed = time.time() - start_time

    click.echo(f"\n{'='*60}")
    click.echo(f"Predictions: {len(results_sorted)} | Thermostable (>{threshold}°C): {sum(1 for r in results_sorted if r['thermostable'] == 'Yes')}")
    click.echo(f"Time: {elapsed:.2f}s")

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        outfile = os.path.join(outdir, Path(input).stem + ".csv")

        with open(outfile, "w", newline="") as f:
            writer = csv.writer(f, delimiter=delimiter)
            writer.writerow(["Rank", "ID", "Predicted Tm [°C]", "Thermostable"])
            for rank, row in enumerate(results_sorted, 1):
                writer.writerow([rank, row["id"], row["tm"], row["thermostable"]])

        click.echo(f"Saved to: {outfile}")


if __name__ == "__main__":
    predict()
