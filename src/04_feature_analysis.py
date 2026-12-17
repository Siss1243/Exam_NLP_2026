"""
Description
-----------
Analyze linguistic feature distributions and within-year variation.

Produce descriptive statistics, Spearman correlations, and yearly
mean/standard-deviation plots for four linguistic dimensions.

Examples
--------
Analyze the default exam feature dataset:
    python -m src.04_analyze_features

Analyze another arXiv category:
    python -m src.04_analyze_features --category math.CO

Run through master:
    python master.py --analyze
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Local imports
import config
from style_profiler.profiler import AVAILABLE_FEATURES


# =============================================================================
# PATHS
# =============================================================================

def get_paths(category):
    """Return input and output paths for the selected category."""

    if category not in config.CATEGORY_DIRS:
        raise ValueError(f"Unknown category: {category}")

    category_dir = config.CATEGORY_DIRS[category]

    input_path = (
        config.OUTPUT_DIR
        / "features"
        / category_dir
        / "abstracts_features.csv")

    output_dir = (
        config.OUTPUT_DIR
        / "analysis"
        / category_dir)

    return input_path, output_dir


# Text length variable for descriptive analysis
LENGTH_COLUMN = "prose_word_count"

# =============================================================================
# Functions
# =============================================================================

def validate_data(data):
    """
    Validate the feature dataset for descriptive analysis.
    """

    # Validate required columns
    required = {"year", LENGTH_COLUMN, *config.FEATURES}
    missing = sorted(required - set(data.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}")

    if data.empty:
        raise ValueError(
            "Input dataset is empty.")

    # Verify consistency between configuration and profiler
    if tuple(config.FEATURES) != tuple(AVAILABLE_FEATURES):
        raise ValueError(
            "Configured features do not match profiler features.")

    # Convert analysis columns to numeric values
    data = data.copy()

    for column in required:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise")

        if np.isinf(data[column].to_numpy(dtype=float)).any():
            raise ValueError(
                f"Infinite values in {column}.")

    # Validate publication years
    if data["year"].isna().any():
        raise ValueError(
            "Year contains missing values.")

    if not np.all(data["year"] == data["year"].astype(int)):
        raise ValueError(
            "Publication years must be whole numbers.")

    data["year"] = data["year"].astype(int)

    return data



def summarize_features(data):
    """
    Calculate pooled descriptive statistics for linguistic features.
    """

    rows = []

    # Calculate descriptive statistics for each linguistic feature
    for dimension, features in config.FEATURE_GROUPS.items():
        for feature in features:
            values = data[feature]

            # Calculate the percentage of zero values among valid observations
            n_valid = int(values.count())
            zero_pct = (
                100 * values.eq(0).sum() / n_valid
                if n_valid > 0 else np.nan)

            rows.append({
                "dimension": dimension,
                "feature": feature,
                "n_valid": n_valid,
                "missing_pct": float(100 * values.isna().mean()),
                "zero_pct": float(zero_pct),
                "mean": float(values.mean()),
                "sd": float(values.std()),
                "median": float(values.median()),
                "iqr": float(values.quantile(0.75) - values.quantile(0.25)),
                "min": float(values.min()),
                "max": float(values.max()),})

    return pd.DataFrame(rows)



def summarize_yearly_features(data):
    """
    Calculate yearly descriptive statistics for linguistic features.
    """

    rows = []

    # Calculate descriptive statistics for each feature and year
    for year, group in data.groupby("year", sort=True):
        for dimension, features in config.FEATURE_GROUPS.items():
            for feature in features:
                values = group[feature]

                rows.append({
                    "year": int(year),
                    "dimension": dimension,
                    "feature": feature,
                    "n_valid": int(values.count()),
                    "mean": float(values.mean()),
                    "sd": float(values.std()),
                    "median": float(values.median()),
                    "iqr": float(values.quantile(0.75) - values.quantile(0.25)),})

    return pd.DataFrame(rows)


def summarize_yearly_length(data):
    """
    Calculate yearly descriptive statistics for abstract length.

    Summarize central tendency and within-year variation.
    """

    rows = []

    # Calculate abstract length statistics for each year
    for year, group in data.groupby("year", sort=True):
        values = group[LENGTH_COLUMN]

        rows.append({
            "year": int(year),
            "n_valid": int(values.count()),
            "mean": float(values.mean()),
            "sd": float(values.std()),
            "median": float(values.median()),
            "iqr": float(values.quantile(0.75) - values.quantile(0.25)),})

    return pd.DataFrame(rows)



def calculate_correlations(data):
    """
    Calculate pooled Spearman correlations for linguistic features.

    Includes pairwise feature correlations and correlations
    between each feature and abstract length.
    """

    # Calculate correlations between linguistic features
    features = list(config.FEATURES)
    correlation_matrix = data[features].corr(method="spearman")

    rows = []

    # Calculate correlations between each feature and text length
    for dimension, feature_names in config.FEATURE_GROUPS.items():
        for feature in feature_names:
            pair = data[[feature, LENGTH_COLUMN]].dropna()

            rho = (pair[feature].corr(
                    pair[LENGTH_COLUMN],
                    method="spearman")
                if len(pair) > 1 else np.nan)

            rows.append({
                "dimension": dimension,
                "feature": feature,
                "length_variable": LENGTH_COLUMN,
                "n_valid": len(pair),
                "spearman_rho": float(rho),})

    return correlation_matrix, pd.DataFrame(rows)




def plot_yearly_features(yearly_summary, output_dir):
    """
    Plot yearly descriptive statistics for linguistic features.

    Generate separate mean and SD figures for each dimension.
    """

    # Create figure directory
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Plot yearly mean and SD for each linguistic dimension
    for dimension, features in config.FEATURE_GROUPS.items():
        for metric, ylabel in (("mean", "Mean"), ("sd", "Standard deviation")):

            # Create separate subplot for each feature
            fig, axes = plt.subplots(
                len(features), 1,
                figsize=(9, max(5, 2.15 * len(features))),
                sharex=True, squeeze=False, constrained_layout=True)

            for ax, feature in zip(axes[:, 0], features):
                subset = yearly_summary.loc[
                    yearly_summary["feature"] == feature].sort_values("year")

                ax.plot(
                    subset["year"], subset[metric],
                    marker="o", markersize=3)

                ax.set_ylabel(ylabel)
                ax.set_title(feature, loc="left", fontsize=10)
                
                ax.grid(alpha=0.25)
                ax.tick_params(axis="x", labelbottom=True)

            # Add shared labels and title
            axes[-1, 0].set_xlabel("Submission year")
            fig.suptitle(f"{dimension.capitalize()}: yearly {ylabel.lower()}")

            # Save figure
            fig.savefig(figure_dir / f"{dimension}_{metric}_by_year.png", dpi=180)
            plt.close(fig)



def plot_correlations(correlation_matrix, output_dir):
    """
    Plot pooled Spearman correlations between linguistic features.

    Visualize positive and negative feature relationships.
    """

    # Create figure directory
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Order features according to linguistic dimensions
    features = list(config.FEATURES)
    
    correlation_matrix = correlation_matrix.loc[features, features]

    # Plot Spearman correlation matrix
    fig, ax = plt.subplots(figsize=(12, 10), constrained_layout=True)

    image = ax.imshow(
        correlation_matrix.to_numpy(),
        vmin=-1, vmax=1, cmap="coolwarm")

    ax.set_xticks(
        np.arange(len(features)), labels=features,
        rotation=90, fontsize=8)
    ax.set_yticks(
        np.arange(len(features)), labels=features,
        fontsize=8)

    ax.set_title("Spearman correlations between linguistic features")

    # Add correlation color scale
    fig.colorbar(image, ax=ax, label="Spearman rho", shrink=0.8)

    # Save figure
    fig.savefig(figure_dir / "feature_correlation_heatmap.png", dpi=180)
    plt.close(fig)



def analyze_features(data, output_dir):
    """
    Run descriptive analyses of linguistic features
    """

    # Validate and prepare feature data
    data = validate_data(data)

    # Calculate descriptive statistics
    descriptives = summarize_features(data)
    yearly = summarize_yearly_features(data)
    yearly_length = summarize_yearly_length(data)

    # Calculate Spearman correlations
    correlations, length_correlations = calculate_correlations(data)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save analysis tables
    tables = {
        "feature_descriptives": descriptives,
        "yearly_feature_summary": yearly,
        "yearly_length_summary": yearly_length,
        "feature_correlations": correlations,
        "feature_length_correlations": length_correlations,}

    for filename, table in tables.items():
        table.to_csv(
            output_dir / f"{filename}.csv",
            index=(filename == "feature_correlations"))

    # Generate figures
    plot_yearly_features(yearly, output_dir)
    plot_correlations(correlations, output_dir)

    return tables


# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """Set up command-line arguments for feature analysis."""

    parser = argparse.ArgumentParser(
        description="Analyze within-year variation in linguistic features.")

    # Select arXiv category
    parser.add_argument(
        "--category", choices=tuple(config.CATEGORY_DIRS),
        default=config.ARXIV_CATEGORY,
        help="arXiv category to analyze.")

    # Optional input and output paths
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Override the input feature CSV.")

    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override the analysis output directory.")

    return parser



# =============================================================================
# Main
# =============================================================================

def main(data=None, category=config.ARXIV_CATEGORY,
         input_path=None, output_dir=None):
    """
    Load feature data and run descriptive analyses.
    """

    # Resolve category-specific paths
    default_input, default_output = get_paths(category)
    input_path = Path(input_path) if input_path is not None else default_input
    output_dir = Path(output_dir) if output_dir is not None else default_output

    # Load feature data if not provided
    if data is None:
        if not input_path.is_file():
            raise FileNotFoundError(f"Feature dataset not found: {input_path}")

        print(f"Loading feature data: {input_path}")
        data = pd.read_csv(input_path, dtype={"id": str})

    # Run descriptive feature analysis
    print(f"Analyzing {len(data):,} abstracts...")
    tables = analyze_features(data, output_dir)

    print(f"Analyzed features: {len(config.FEATURES)}")
    print(f"Saved tables and figures to: {output_dir}")

    return tables


# Run from command line
if __name__ == "__main__":
    args = setup_parser().parse_args()
    
    main(
        category=args.category,
        input_path=args.input,
        output_dir=args.output,)
