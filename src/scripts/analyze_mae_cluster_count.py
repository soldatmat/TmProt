#!/usr/bin/env python
"""
Analyze correlation between cluster count and prediction errors (MAE).
Compares MAE against the cluster_count from test set CSV.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy import stats
from typing import Tuple


def extract_test_embeddings(
    promelt_csv: str,
    embeddings_csv: str,
    project_root: Path
) -> bool:
    """
    Extract ESM2 embeddings for test set using extract_esm2_embeddings.py script.

    Args:
        promelt_csv: Path to ProMelt raw CSV
        embeddings_csv: Output path for embeddings
        project_root: Project root directory

    Returns:
        True if successful, False otherwise
    """
    import subprocess

    script_path = project_root / "src" / "scripts" / "extract_esm2_embeddings.py"

    cmd = [
        "python", str(script_path),
        "-f", str(promelt_csv),
        "-o", str(embeddings_csv.parent),
        "--model_name", "esm2_t33_650M_UR50D",
        "--repr_layer", "33",
        "--split", "test"
    ]

    print("  Extracting ESM2 embeddings for test set (this may take a few minutes)...")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)

    try:
        subprocess.run(cmd, check=True, cwd=str(project_root), env=env)
        if os.path.exists(embeddings_csv):
            return True
        else:
            print(f"  ✗ Embeddings not found at {embeddings_csv}")
            return False
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Embedding extraction failed: {e}")
        return False


def load_test_predictions(
    model_path: str,
    promelt_csv: str,
    embeddings_csv: str,
    project_root: Path
) -> pd.DataFrame:
    """
    Load baseline MLP model and generate test set predictions.

    Args:
        model_path: Path to saved MLP model (.joblib)
        promelt_csv: Path to ProMelt raw CSV with ProteinID and Tm
        embeddings_csv: Path to test embeddings CSV
        project_root: Project root directory

    Returns:
        DataFrame with ProteinID, Tm_Actual, Tm_Predicted, MAE
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    mlp = joblib.load(model_path)
    print(f"✓ Loaded model from {model_path}")

    # Generate embeddings if they don't exist
    if not os.path.exists(embeddings_csv):
        print(f"⚠ Embeddings not found at {embeddings_csv}")
        print("  Generating embeddings for test set...")
        if not extract_test_embeddings(promelt_csv, embeddings_csv, project_root):
            raise RuntimeError("Failed to extract test embeddings")

    # Load embeddings
    embeddings_df = pd.read_csv(embeddings_csv).dropna()
    print(f"✓ Loaded {len(embeddings_df)} test embeddings")

    # Rename embedding columns from 'embedding_*' to numeric indices to match model training
    embedding_cols = [col for col in embeddings_df.columns if col.startswith('embedding_')]
    if embedding_cols:
        rename_map = {col: str(int(col.split('_')[1])) for col in embedding_cols}
        embeddings_df = embeddings_df.rename(columns=rename_map)

    # Load Tm labels
    if not os.path.exists(promelt_csv):
        raise FileNotFoundError(f"Test data CSV not found: {promelt_csv}")

    promelt_df = pd.read_csv(promelt_csv)
    test_labels = promelt_df[["ProteinID", "Tm"]]
    print(f"✓ Loaded {len(test_labels)} test labels")

    # Merge labels with embeddings
    merged_df = pd.merge(test_labels, embeddings_df, on="ProteinID")

    X_test = merged_df.drop(columns=["ProteinID", "Tm"])
    y_test = merged_df["Tm"]
    protein_ids = merged_df["ProteinID"]

    # Generate predictions
    y_pred = mlp.predict(X_test)

    # Create results DataFrame
    results_df = pd.DataFrame({
        'ProteinID': protein_ids,
        'Tm_Actual': y_test.values,
        'Tm_Predicted': y_pred,
        'MAE': np.abs(y_test.values - y_pred)
    })

    print(f"✓ Generated predictions for {len(results_df)} test samples")
    return results_df


def main():
    """Main analysis workflow."""
    parser = argparse.ArgumentParser(
        description="Analyze cluster count vs baseline MLP prediction errors for test set"
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="baseline_mlp",
        help="Run name/directory of the MLP model (default: baseline_mlp)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent

    # Paths
    model_path = project_root / "models" / args.run_name / "mlp.joblib"
    promelt_csv = project_root / "data" / "promelt" / "raw" / "test_promelt_seq.csv"
    embeddings_csv = project_root / "data" / "promelt" / "processed" / "dataset_esm2_test.csv"
    output_csv = project_root / "data" / "promelt" / "processed" / f"mae_cluster_analysis_{args.run_name}.csv"
    output_plot = project_root / "images" / f"mae_cluster_histogram_{args.run_name}.png"

    os.makedirs(output_plot.parent, exist_ok=True)

    print("\n" + "=" * 70)
    print("MAE vs CLUSTER COUNT ANALYSIS")
    print(f"Model: {args.run_name}")
    print("=" * 70)

    # Step 1: Load predictions
    print("\n[1/3] Loading test set predictions...")
    try:
        predictions_df = load_test_predictions(
            str(model_path),
            str(promelt_csv),
            str(embeddings_csv),
            project_root
        )
    except Exception as e:
        print(f"✗ Failed to load predictions: {e}")
        return

    # Step 2: Load cluster counts
    print("\n[2/3] Loading cluster counts from test CSV...")
    if not os.path.exists(promelt_csv):
        print(f"✗ Test CSV not found: {promelt_csv}")
        return

    test_df = pd.read_csv(promelt_csv)
    cluster_df = test_df[["ProteinID", "cluster_count"]]
    print(f"✓ Loaded cluster counts for {len(cluster_df)} proteins")

    # Step 3: Merge and create visualization
    print("\n[3/3] Creating results and visualization...")

    merged_df = pd.merge(
        predictions_df,
        cluster_df,
        on='ProteinID',
        how='inner'
    )

    merged_df = merged_df[['ProteinID', 'Tm_Actual', 'MAE', 'cluster_count']]
    merged_df.to_csv(output_csv, index=False)
    print(f"✓ Saved analysis CSV to {output_csv}")

    # Calculate correlation
    r, p = stats.pearsonr(merged_df['MAE'], merged_df['cluster_count'])

    # Create histogram plot
    plt.figure(figsize=(10, 7))
    ax = sns.histplot(
        data=merged_df,
        x='MAE',
        y='cluster_count',
        binwidth=2,
        cmap='Blues',
        cbar=True
    )

    plt.rcParams["axes.edgecolor"] = 'black'
    plt.grid(False)
    plt.xlabel('MAE', fontweight='bold', fontsize=15)
    plt.ylim(0, 80)
    plt.xlim(0, 40)
    plt.ylabel('Number of proteins in cluster', fontweight='bold', fontsize=15)
    plt.tick_params(axis="x", direction="out", length=5, color='black')
    plt.tick_params(axis="y", direction="out", length=5, color='black')

    from matplotlib.patches import Rectangle
    transparent_green_box = Rectangle((0, 0), 5, 80, alpha=0.2, color='green')
    ax.add_patch(transparent_green_box)

    transparent_red_box = Rectangle((5, 10), 35, 70, alpha=0.2, color='red')
    ax.add_patch(transparent_red_box)

    transparent_blue_box = Rectangle((5, 0), 35, 10, alpha=0.2, color='blue')
    ax.add_patch(transparent_blue_box)

    plt.title(f'MLP test', fontweight='bold', fontsize=15)
    ax.text(0.05, 0.85, f'r={r:.2f}, p={p:.2g}', transform=ax.transAxes, fontweight='bold', fontsize=16)

    plt.tight_layout()
    plt.savefig(output_plot, dpi=200, bbox_inches='tight')
    print(f"✓ Saved histogram plot to {output_plot}")
    plt.close()

    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Proteins analyzed:     {len(merged_df)}")
    print(f"\nCluster count:         {merged_df['cluster_count'].mean():.2f} ± {merged_df['cluster_count'].std():.2f}")
    print(f"Min cluster size:      {merged_df['cluster_count'].min()}")
    print(f"Max cluster size:      {merged_df['cluster_count'].max()}")
    print(f"\nMAE:                   {merged_df['MAE'].mean():.2f} ± {merged_df['MAE'].std():.2f}")
    print(f"Pearson r:             {r:.3f}")
    print(f"p-value:               {p:.2g}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
