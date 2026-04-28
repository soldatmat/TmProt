#!/usr/bin/env python
"""
Analyze MAE (Mean Absolute Error) by Organism.
Generates two plots: boxen plot and ridge/density plot by organism.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


def extract_test_embeddings(
    promelt_csv: str,
    embeddings_csv: str,
    project_root: Path
) -> bool:
    """Extract ESM2 embeddings for test set using extract_esm2_embeddings.py script."""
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
    """Load baseline MLP model and generate test set predictions."""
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

    # Rename embedding columns from 'embedding_*' to numeric indices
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


def shorten_name(name):
    """Convert full organism name to shortened format (e.g., 'T. thermophilus')."""
    parts = name.split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {parts[1]}"
    return name


def create_boxen_plot(data_df, output_path):
    """Create boxen plot of MAE by Organism."""
    plt.figure(figsize=(14, 8))
    ax = sns.boxenplot(
        data=data_df,
        x="MAE",
        y="Organism",
        hue="Organism",
        palette="Set2",
        legend=False
    )

    plt.xlabel('Mean Absolute Error [°C]', fontweight='bold', fontsize=14)
    plt.ylabel('Organism', fontweight='bold', fontsize=14)
    plt.title('MAE Distribution by Organism', fontweight='bold', fontsize=16)
    plt.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"✓ Saved boxen plot to {output_path}")
    plt.close()


def create_ridge_plot(data_df, output_path):
    """Create ridge/density plot of MAE by Organism using FacetGrid."""
    # Define organism groupings
    red_group = ['Thermus thermophilus', 'Picrophilus torridus', 'Geobacillus stearothermophilus']
    grey_group = ['Mus musculus', 'Escherichia coli', 'Homo sapiens']
    blue_group = [
        'Bacillus subtilis', 'Saccharomyces cerevisiae', 'Drosophila melanogaster',
        'Danio rerio', 'Arabidopsis thaliana', 'Caenorhabditis elegans', 'Oleispira antarctica'
    ]
    organism_order = red_group + grey_group + blue_group

    # Filter data to only include organisms in our list
    data_filtered = data_df[data_df['Organism'].isin(organism_order)].copy()

    if len(data_filtered) == 0:
        print("⚠ No organisms found in the expected list. Check organism names in test CSV.")
        return

    # Set up color mapping
    vlag = sns.color_palette("vlag", n_colors=10)
    red_shades = [vlag[-1], vlag[-2], vlag[-3]]
    blue_shade = vlag[1]
    grey_shade = "#D3D3D3"

    org_color_map = {
        org: (red_shades[i % 3] if org in red_group else
              grey_shade if org in grey_group else blue_shade)
        for i, org in enumerate(organism_order)
    }
    current_palette = [org_color_map[org] for org in organism_order]

    # Prepare data
    counts_map = data_filtered['Organism'].value_counts().to_dict()
    data_filtered['Organism'] = pd.Categorical(
        data_filtered['Organism'],
        categories=organism_order,
        ordered=True
    )
    data_sorted = data_filtered.sort_values('Organism')

    # Create ridge plot
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})

    g = sns.FacetGrid(
        data_sorted,
        row="Organism",
        hue="Organism",
        aspect=15,
        height=0.7,
        palette=current_palette
    )

    # Map density plots
    g.map(sns.kdeplot, "MAE", bw_adjust=1, fill=True, alpha=1, linewidth=1.5)
    g.map(sns.kdeplot, "MAE", bw_adjust=1, color="white", lw=2)
    g.map(plt.axhline, y=0, lw=1.5, clip_on=False, color='black', alpha=0.7)

    # Format axes
    for i, ax in enumerate(g.axes.flat):
        ax.set_xlim(0, 25)
        ax.set_xticks([0, 10, 20])
        ax.set_ylim(0, None)
        ax.grid(False)

        org_full_name = organism_order[i]
        full_label = f"{shorten_name(org_full_name)} (n = {counts_map.get(org_full_name, 0):,})"

        ax.text(-0.02, 0.1, full_label, fontstyle='italic', fontsize=14,
                color='black', ha='right', va='center', transform=ax.transAxes, clip_on=False)

    g.set_titles("")
    g.set(yticks=[], ylabel="")
    g.despine(bottom=True, left=True)
    g.fig.set_size_inches(15, len(organism_order) * 0.6)
    g.fig.subplots_adjust(hspace=-0.4, top=1.0, bottom=0.15, left=0.45, right=0.98)

    plt.xlabel('Mean Absolute Error [°C]', fontweight='normal', fontsize=16)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved ridge plot to {output_path}")
    plt.close()


def main():
    """Main analysis workflow."""
    parser = argparse.ArgumentParser(
        description="Analyze MAE by Organism for test set"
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
    output_csv = project_root / "data" / "promelt" / "processed" / f"mae_organism_analysis_{args.run_name}.csv"
    boxen_plot = project_root / "images" / f"mae_organism_boxen_{args.run_name}.png"
    ridge_plot = project_root / "images" / f"mae_organism_ridge_{args.run_name}.png"

    os.makedirs(boxen_plot.parent, exist_ok=True)

    print("\n" + "=" * 70)
    print("MAE BY ORGANISM ANALYSIS")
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

    # Step 2: Load organism information
    print("\n[2/3] Loading organism information from test CSV...")
    if not os.path.exists(promelt_csv):
        print(f"✗ Test CSV not found: {promelt_csv}")
        return

    test_df = pd.read_csv(promelt_csv)
    organism_df = test_df[["ProteinID", "Organism"]]
    print(f"✓ Loaded organism info for {len(organism_df)} proteins")

    # Step 3: Merge and create visualizations
    print("\n[3/3] Creating results and visualizations...")

    merged_df = pd.merge(
        predictions_df,
        organism_df,
        on='ProteinID',
        how='inner'
    )

    merged_df = merged_df[['ProteinID', 'Tm_Actual', 'MAE', 'Organism']]
    merged_df.to_csv(output_csv, index=False)
    print(f"✓ Saved analysis CSV to {output_csv}")

    # Create boxen plot
    print("\nGenerating boxen plot...")
    create_boxen_plot(merged_df, str(boxen_plot))

    # Create ridge plot
    print("\nGenerating ridge plot...")
    create_ridge_plot(merged_df, str(ridge_plot))

    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Proteins analyzed:     {len(merged_df)}")
    print(f"\nOrganisms found:       {merged_df['Organism'].nunique()}")
    print(f"\nMAE by Organism:")
    org_stats = merged_df.groupby('Organism')['MAE'].agg(['count', 'mean', 'std', 'min', 'max'])
    print(org_stats.to_string())
    print(f"\nOverall MAE:           {merged_df['MAE'].mean():.2f} ± {merged_df['MAE'].std():.2f}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
