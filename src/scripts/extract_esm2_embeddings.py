"""
Extract ESM2 650M embeddings from CSV and save as dataset_esm2.csv.

This script:
1. Loads sequences from input CSV (requires ProteinID and sequence columns)
2. Converts to temporary FASTA format
3. Uses official extract.py logic to extract mean embeddings
4. Collects .pt files into dataset_esm2.csv in the output folder
"""

import os
import tempfile
import pathlib
import torch
import pandas as pd
import argparse
import warnings

try:
    from esm import pretrained, FastaBatchedDataset, MSATransformer
    ESM_AVAILABLE = True
except ImportError:
    ESM_AVAILABLE = False

from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_warn_always(False)


def csv_to_fasta(csv_path: str, fasta_path: str) -> bool:
    """
    Convert CSV with ProteinID and sequence to FASTA format.

    Args:
        csv_path: Path to input CSV
        fasta_path: Path to output FASTA

    Returns:
        True if successful, False otherwise
    """
    try:
        df = pd.read_csv(csv_path)

        if "ProteinID" not in df.columns or "sequence" not in df.columns:
            print("Error: CSV must contain 'ProteinID' and 'sequence' columns.")
            return False

        # Clean and filter
        df = df.dropna(subset=["sequence"])
        df["sequence"] = df["sequence"].str.strip()
        df = df[df["sequence"].str.len().between(20, 2000)]

        if df.empty:
            print("Error: No valid sequences after filtering.")
            return False

        # Create FASTA records
        records = []
        for _, row in df.iterrows():
            record = SeqRecord(
                Seq(row["sequence"]),
                id=row["ProteinID"],
                description=""
            )
            records.append(record)

        SeqIO.write(records, fasta_path, "fasta")
        print(f"Created FASTA with {len(records)} sequences: {fasta_path}")
        return True

    except Exception as e:
        print(f"Error converting CSV to FASTA: {e}")
        return False


def extract_embeddings(
    fasta_file: pathlib.Path,
    output_dir: pathlib.Path,
    model_name: str = "esm2_t33_650M_UR50D",
    repr_layer: int = 33,
    toks_per_batch: int = 4096,
    truncation_seq_length: int = 1022,
    nogpu: bool = False,
) -> None:
    """
    Extract mean embeddings using official extract.py logic.

    Args:
        fasta_file: Path to FASTA file
        output_dir: Output directory for .pt files
        model_name: ESM2 model name
        repr_layer: Representation layer
        toks_per_batch: Tokens per batch
        truncation_seq_length: Max sequence length
        nogpu: Don't use GPU
    """
    if not ESM_AVAILABLE:
        print("Error: 'esm' package not found. Install fair-esm.")
        return

    # Load model
    print(f"Loading model: {model_name}")
    model, alphabet = pretrained.load_model_and_alphabet(model_name)
    model.eval()

    if isinstance(model, MSATransformer):
        raise ValueError("This script does not handle MSA Transformer models.")

    if torch.cuda.is_available() and not nogpu:
        model = model.cuda()
        print("Transferred model to GPU")

    # Prepare dataset
    dataset = FastaBatchedDataset.from_file(fasta_file)
    batches = dataset.get_batch_indices(toks_per_batch, extra_toks_per_seq=1)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=alphabet.get_batch_converter(truncation_seq_length),
        batch_sampler=batches
    )
    print(f"Read {fasta_file} with {len(dataset)} sequences")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Adjust repr_layer index
    repr_layer_idx = (repr_layer + model.num_layers + 1) % (model.num_layers + 1)

    # Extract embeddings
    print(f"Extracting mean embeddings (layer {repr_layer})...")
    with torch.no_grad():
        for batch_idx, (labels, strs, toks) in enumerate(data_loader):
            print(f"Processing batch {batch_idx + 1} of {len(batches)}")

            if torch.cuda.is_available() and not nogpu:
                toks = toks.to(device="cuda", non_blocking=True)

            out = model(toks, repr_layers=[repr_layer_idx], return_contacts=False)
            representations = out["representations"][repr_layer_idx].to(device="cpu")

            for i, label in enumerate(labels):
                output_file = output_dir / f"{label}.pt"
                output_file.parent.mkdir(parents=True, exist_ok=True)

                truncate_len = min(truncation_seq_length, len(strs[i]))
                mean_repr = representations[i, 1: truncate_len + 1].mean(0).clone()

                result = {
                    "label": label,
                    "mean_representations": {repr_layer_idx: mean_repr}
                }

                torch.save(result, output_file)

    torch.cuda.empty_cache()
    print(f"Embeddings saved to {output_dir}")


def collect_embeddings(
    embedding_dir: pathlib.Path,
    output_path: pathlib.Path,
    repr_layer: int = 33,
) -> None:
    """
    Collect .pt files into a single CSV with flattened embeddings.

    Args:
        embedding_dir: Directory containing .pt files
        output_path: Output CSV path
        repr_layer: Representation layer to extract
    """
    rows = []

    pt_files = sorted(embedding_dir.glob("*.pt"))
    if not pt_files:
        print("No .pt files found.")
        return

    print(f"Collecting {len(pt_files)} embeddings...")
    for pt_file in pt_files:
        try:
            data = torch.load(pt_file, map_location="cpu")
            pid = data["label"]

            # Get mean representation
            repr_layer_idx = list(data["mean_representations"].keys())[0]
            tensor = data["mean_representations"][repr_layer_idx].numpy()

            row = {"ProteinID": pid}
            row.update({f"embedding_{i}": val for i, val in enumerate(tensor)})
            rows.append(row)

        except Exception as e:
            print(f"Error processing {pt_file.name}: {e}")
            continue

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} embeddings to {output_path}")
    print(f"Shape: {df.shape}")


def main(csv_file: str, output_dir: str, model_name: str, repr_layer: int,
         toks_per_batch: int, nogpu: bool = False, split: str | None = None) -> None:
    """
    Main pipeline: CSV -> FASTA -> extract -> collect CSV.

    If split is given, filters rows where the 'stage' column equals split
    before extracting embeddings.
    """
    output_path = pathlib.Path(output_dir)
    temp_dir = output_path / ".temp_fasta"
    embeddings_dir = output_path / ".temp_embeddings"

    # Determine output filename
    split_suffix = f"_{split}" if split else ""
    final_csv_name = f"dataset_esm2{split_suffix}.csv"

    if split:
        # Filter the CSV to the requested split and write a temporary file
        df_full = pd.read_csv(csv_file)
        if "stage" not in df_full.columns:
            print(f"Error: 'stage' column not found in {csv_file}")
            return
        df_split = df_full[df_full["stage"] == split]
        if df_split.empty:
            print(f"Error: no rows with stage='{split}' in {csv_file}")
            return
        temp_dir.mkdir(parents=True, exist_ok=True)
        filtered_csv = str(temp_dir / f"{split}_sequences.csv")
        df_split.to_csv(filtered_csv, index=False)
        print(f"Filtered to {len(df_split)} '{split}' sequences")
        csv_file = filtered_csv

    try:
        # Step 1: Convert CSV to FASTA
        temp_dir.mkdir(parents=True, exist_ok=True)
        fasta_file = temp_dir / "sequences.fasta"

        if not csv_to_fasta(csv_file, str(fasta_file)):
            return

        # Step 2: Extract embeddings
        extract_embeddings(
            fasta_file=fasta_file,
            output_dir=embeddings_dir,
            model_name=model_name,
            repr_layer=repr_layer,
            toks_per_batch=toks_per_batch,
            nogpu=nogpu,
        )

        # Step 3: Collect to CSV
        final_csv = output_path / final_csv_name
        collect_embeddings(
            embedding_dir=embeddings_dir,
            output_path=final_csv,
            repr_layer=repr_layer,
        )

        print(f"\n✓ Complete! Results in {final_csv}")

    finally:
        # Cleanup temporary files
        import shutil
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        if embeddings_dir.exists():
            shutil.rmtree(embeddings_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract ESM2 650M mean embeddings from CSV and save to dataset_esm2.csv"
    )
    parser.add_argument(
        "-f", "--csv_file",
        required=True,
        help="Input CSV file with ProteinID and sequence columns"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Output directory (dataset_esm2.csv will be saved here)"
    )
    parser.add_argument(
        "-m", "--model_name",
        default="esm2_t33_650M_UR50D",
        help="ESM2 model name (default: esm2_t33_650M_UR50D)"
    )
    parser.add_argument(
        "--repr_layer",
        type=int,
        default=33,
        help="Representation layer (default: 33)"
    )
    parser.add_argument(
        "--toks_per_batch",
        type=int,
        default=4096,
        help="Tokens per batch (default: 4096)"
    )
    parser.add_argument(
        "--nogpu",
        action="store_true",
        help="Do not use GPU even if available"
    )
    parser.add_argument(
        "--split",
        default=None,
        help="If provided, filter rows where 'stage' column equals this value (e.g. train, val, test)"
    )

    args = parser.parse_args()

    main(
        csv_file=args.csv_file,
        output_dir=args.output_dir,
        model_name=args.model_name,
        repr_layer=args.repr_layer,
        toks_per_batch=args.toks_per_batch,
        nogpu=args.nogpu,
        split=args.split,
    )
