
"""
Description
-----------
Analyze stylistic homogenization of academic abstracts over time.

Standardize linguistic features across the pooled corpus and
calculate each abstract's distance to its yearly stylistic centroid.

The analysis includes yearly dispersion, feature decomposition,
linguistic dimensions, and robustness scenarios.


Examples
--------
Run independently:
    python -m src.05_centroid_analysis

Run another category:
    python -m src.05_centroid_analysis --category math.CO

Run through master:
    python master.py --centroid

Notes
-----
Mean squared Euclidean distance is the primary measure of
within-year stylistic dispersion.

Lower dispersion indicates greater stylistic homogeneity.
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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
        / "centroid"
        / category_dir)

    return input_path, output_dir


# =============================================================================
# Constants
# =============================================================================

LENGTH_COLUMN = "prose_word_count"

# =============================================================================
# Functions
# =============================================================================



def validate_data(data):
    """
    Validate the feature dataset and retain complete observations.
    """

    # Check required columns
    required = {"year", LENGTH_COLUMN, *config.FEATURES}
    missing = sorted(required - set(data.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}")

    if data.empty:
        raise ValueError(
            "Input dataset is empty.")

    # Convert analysis columns to numeric values
    data = data.copy()

    for column in required:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise")

        if np.isinf(data[column].to_numpy(dtype=float)).any():
            raise ValueError(
                f"Infinite values in {column}.")

    # Remove observations with missing values
    complete = data.dropna(
        subset=list(required)).copy()

    if complete.empty:
        raise ValueError(
            "No complete observations remain.")

    # Validate text lengths
    if (complete[LENGTH_COLUMN] <= 0).any():
        raise ValueError(
            "Text lengths must be positive.")

    # Validate publication years
    if not np.all(
        complete["year"] == complete["year"].astype(int)):
        raise ValueError(
            "Publication years must be whole numbers.")

    complete["year"] = complete["year"].astype(int)

    if complete["year"].nunique() < 2:
        raise ValueError(
            "At least two years are required.")

    if (complete.groupby("year").size() < 2).any():
        raise ValueError(
            "At least two abstracts per year are required.")

    return complete.reset_index(drop=True)


def standardize_features(data):
    """
    Standardize linguistic features using pooled z-score scaling.

    same scaler is fitted across all years
    """

    # Select linguistic features
    features = list(config.FEATURES)

    # Standardize features across the pooled corpus
    scaler = StandardScaler()
    matrix = scaler.fit_transform(data[features].to_numpy(dtype=float))

    # Check for features without variation
    constant = [
        feature for feature, variance in zip(features, scaler.var_)
        if variance <= 0]

    if constant:
        raise ValueError(f"Features with zero pooled variance: {constant}")

    return matrix, features, scaler


def calculate_yearly_dispersion(matrix, years, feature_names):
    """
    Calculate within-year stylistic dispersion.

    Returns yearly dispersion, individual centroid distances,
    feature variances, and dimension-level dispersion.
    """

    yearly_rows = []
    abstract_rows = []
    feature_rows = []
    dimension_rows = []

    # Calculate centroid distances for each year
    for year in np.sort(np.unique(years)):
        indices = np.flatnonzero(years == year)
        values = matrix[indices]

        # Calculate yearly centroid and deviations
        centroid = values.mean(axis=0)
        deviations = values - centroid

        # Calculate Euclidean and squared Euclidean distances
        squared_distances = np.sum(deviations ** 2, axis=1)
        distances = np.sqrt(squared_distances)

        # Calculate within-year feature variances
        feature_variances = np.mean(deviations ** 2, axis=0)
        total_variance = feature_variances.sum()

        # Summarize yearly dispersion
        yearly_rows.append({
            "year": int(year),
            "n_abstracts": len(values),
            "mean_squared_distance": float(squared_distances.mean()),
            "mean_distance": float(distances.mean()),
            "sd_distance": float(distances.std(ddof=1)),
            "median_distance": float(np.median(distances)),})

        # Store individual distances for statistical analysis
        for position, distance, squared in zip(
            indices, distances, squared_distances):
            abstract_rows.append({
                "row_index": int(position),
                "year": int(year),
                "distance_to_centroid": float(distance),
                "squared_distance_to_centroid": float(squared),})

        # Calculate feature-level contributions
        for feature, variance in zip(feature_names, feature_variances):
            dimension = next(
                dim for dim, members in config.FEATURE_GROUPS.items()
                if feature in members)

            feature_rows.append({
                "year": int(year),
                "dimension": dimension,
                "feature": feature,
                "within_year_variance": float(variance),
                "pct_of_total_dispersion": (
                    float(100 * variance / total_variance)
                    if total_variance > 0 else np.nan),})

        # Calculate dimension-level dispersion
        for dimension, members in config.FEATURE_GROUPS.items():
            selected = [feature_names.index(feature)
                for feature in members if feature in feature_names]

            if not selected:
                continue

            dimension_squared = np.sum(deviations[:, selected] ** 2, axis=1)

            dimension_rows.append({
                "year": int(year),
                "dimension": dimension,
                "n_features": len(selected),
                "mean_squared_distance": float(dimension_squared.mean()),
                "mean_squared_per_feature": float(dimension_squared.mean() / len(selected)),
                "mean_distance": float(np.sqrt(dimension_squared).mean()),})

    return (
        pd.DataFrame(yearly_rows),
        pd.DataFrame(abstract_rows),
        pd.DataFrame(feature_rows),
        pd.DataFrame(dimension_rows),)



def summarize_feature_contributions(feature_dispersion):
    """
    Calculate annual changes in within-year feature variance.
    """

    # Sort features chronologically
    contributions = feature_dispersion.sort_values(["feature", "year"]).copy()

    # Calculate changes relative to the previous year
    contributions["change_in_variance"] = (
        contributions.groupby("feature")["within_year_variance"].diff())

    # Calculate percentage changes
    previous_variance = (
        contributions.groupby("feature")["within_year_variance"].shift(1))

    contributions["pct_change"] = (
        100 * contributions["change_in_variance"]
        / previous_variance.replace(0, np.nan))

    # Add the previous year for reference
    contributions["previous_year"] = (contributions.groupby("feature")["year"].shift(1))

    # Exclude the first year, which has no before observation
    contributions = contributions.dropna(subset=["previous_year"]).copy()

    contributions["previous_year"] = contributions["previous_year"].astype(int)

    return contributions.sort_values(["year", "change_in_variance"]).reset_index(drop=True)



def length_adjusted_matrix(matrix, lengths):
    """
    Adjust linguistic features for pooled text-length associations.

    Remove linear and quadratic length effects across all years.
    """

    # Standardize text length
    lengths = np.asarray(lengths, dtype=float)
    scaled_length = (lengths - lengths.mean()) / lengths.std(ddof=0)

    # Construct the quadratic regression model
    design = np.column_stack([
        np.ones(len(lengths)),
        scaled_length,
        scaled_length ** 2,])

    # Estimate the relationship between length and each feature
    coefficients = np.linalg.lstsq(design, matrix, rcond=None)[0]

    # Remove predicted length effects
    adjusted_matrix = matrix - design @ coefficients

    return adjusted_matrix



def run_robustness(matrix, years, lengths, features):
    """
    Calculate yearly stylistic dispersion under robustness scenarios.

    Returns annual dispersion estimates for subsequent statistical testing.
    """

    # Calculate equal weights for the four linguistic dimensions
    weights = np.array([
        1 / np.sqrt(len(members))
        for feature in features
        for members in config.FEATURE_GROUPS.values()
        if feature in members])

    # Define robustness scenarios
    scenarios = {
        "primary": (matrix, years, features),

        "length_adjusted": (
            length_adjusted_matrix(matrix, lengths),
            years,
            features),

        "equal_dimension_weights": (
            matrix * weights,
            years,
            features),}

    # Exclude one feature at a time without refitting the scaler
    for name, excluded_feature in config.ROBUSTNESS_FEATURE_EXCLUSIONS.items():
        if excluded_feature not in features:
            raise ValueError(
                f"Missing robustness feature: {excluded_feature}")

        selected = [
            i for i, feature in enumerate(features)
            if feature != excluded_feature]

        scenarios[name] = (
            matrix[:, selected], years,
            [features[i] for i in selected])

    #Exclude 2026 while retaining the original pooled scaling
    if config.END_YEAR in years:
        keep = years != config.END_YEAR

        if np.unique(years[keep]).size >= 2:
            scenarios["without_final_year"] = (
                matrix[keep], years[keep], features)

    # calculate yearly dispersion for each scenario
    results = []

    for name, (values, scenario_years, names) in scenarios.items():
        yearly, _, _, _ = calculate_yearly_dispersion(
            values, scenario_years, names)

        yearly["scenario"] = name
        yearly["n_features"] = len(names)
        results.append(yearly)

    return pd.concat(results, ignore_index=True)



def plot_yearly_dispersion(yearly, output_dir):
    """
    Plot yearly squared and ordinary Euclidean centroid distances.

    Save separate figures for both dispersion measures.
    """

    # Create figure directory
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Define dispersion measures and output filenames
    metrics = {
        "mean_squared_distance": (
            "Mean squared Euclidean distance",
            "yearly_squared_distance.png",),

        "mean_distance": (
            "Mean Euclidean distance",
            "yearly_mean_distance.png",),}

    # Plot yearly dispersion for each measure
    for metric, (ylabel, filename) in metrics.items():
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)

        ax.plot(
            yearly["year"], yearly[metric],
            marker="o", linewidth=2)

        ax.set(
            xlabel="Submission year",
            ylabel=ylabel,
            title="Within-year stylistic dispersion over time")

        ax.set_xticks(yearly["year"])
        ax.grid(alpha=0.25)

        # Save figure
        fig.savefig(figure_dir / filename, dpi=180)
        plt.close(fig)



def plot_feature_contributions(contributions, output_dir):
    """
    Plot annual changes in within-year feature variance.

    Negative values indicate homogenization, while positive values
    indicate increasing stylistic dispersion.
    """

    # Create figure directory
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Reshape annual feature changes into a matrix
    heatmap = contributions.pivot(index="feature", columns="year", values="change_in_variance")

    # Preserve the predefined linguistic feature order
    features = list(config.FEATURES)
    
    heatmap = heatmap.reindex(features)

    # Use a symmetric color scale centered at zero
    limit = np.nanmax(np.abs(heatmap.to_numpy()))

    if not np.isfinite(limit) or limit == 0:
        limit = 1.0

    # Plot annual changes in feature variance
    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)

    image = ax.imshow(
        heatmap.to_numpy(),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto")

    ax.set_xticks(np.arange(len(heatmap.columns)))
    ax.set_xticklabels(heatmap.columns.astype(int))

    ax.set_yticks(np.arange(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)

    ax.set(
        xlabel="Submission year",
        ylabel="Linguistic feature",
        title="Annual changes in within-year feature variance")

    # Add color scale
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Change in variance from previous year")

    # Save figure
    fig.savefig(figure_dir / "feature_dispersion_changes.png", dpi=180)
    plt.close(fig)



def plot_dimension_dispersion(dimensions, output_dir):
    """
    Plot yearly stylistic dispersion by linguistic dimension.

    Normalize squared dispersion by the number of features
    to allow comparisons across dimensions.
    """

    # Create figure directory
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Plot yearly dispersion for each linguistic dimension
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)

    for dimension, group in dimensions.groupby("dimension"):
        group = group.sort_values("year")

        ax.plot(
            group["year"], group["mean_squared_per_feature"],
            marker="o", linewidth=2, label=dimension.capitalize())

    ax.set(
        xlabel="Submission year",
        ylabel="Mean squared dispersion per feature",
        title="Within-year stylistic dispersion by linguistic dimension")

    ax.set_xticks(sorted(dimensions["year"].unique()))
    ax.grid(alpha=0.25)
    ax.legend(title="Dimension")

    # Save figure
    fig.savefig(
        figure_dir / "dimension_dispersion.png", dpi=180)
    plt.close(fig)



def analyze_centroids(data, output_dir):
    """
    Run the centroid analysis and save results.
    """

    # Validate analysis configuration
    if config.SCALING_METHOD != "zscore" or config.SCALING_REFERENCE != "pooled":
        raise ValueError("Centroid analysis requires pooled z-score scaling.")

    if config.DISTANCE_METRIC != "squared_euclidean":
        raise ValueError("Primary distance metric must be squared_euclidean.")

    # Validate and prepare data
    original_count = len(data)
    data = validate_data(data)
    excluded_count = original_count - len(data)

    matrix, features, scaler = standardize_features(data)
    years = data["year"].to_numpy(dtype=int)
    lengths = data[LENGTH_COLUMN].to_numpy(dtype=float)

    # Calculate yearly centroid dispersion
    yearly, distances, feature_dispersion, dimensions = (
        calculate_yearly_dispersion(matrix, years, features))

    # Attach abstract identifiers for subsequent statistical analysis
    if "id" in data.columns:
        distances["id"] = data.iloc[
            distances["row_index"].to_numpy()
        ]["id"].to_numpy()

    # Calculate annual feature contributions and robustness scenarios
    contributions = summarize_feature_contributions(feature_dispersion)
    robustness = run_robustness(matrix, years, lengths, features)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save analysis tables
    tables = {
        "abstract_distances": distances,
        "yearly_dispersion": yearly,
        "feature_dispersion_by_year": feature_dispersion,
        "feature_dispersion_contributions": contributions,
        "dimension_dispersion": dimensions,
        "robustness_yearly_dispersion": robustness,}

    for filename, table in tables.items():
        table.to_csv(output_dir / f"{filename}.csv", index=False)

    # Generate figures
    plot_yearly_dispersion(yearly, output_dir)
    plot_feature_contributions(contributions, output_dir)
    plot_dimension_dispersion(dimensions, output_dir)

    # Save analysis configuration and scaling parameters
    metadata = {
        "n_input": original_count,
        "n_complete": len(data),
        "n_excluded_missing": excluded_count,
        "features": features,
        "years": [int(year) for year in np.unique(years)],
        "scaling": "pooled_zscore",
        "primary_metric": config.DISTANCE_METRIC,
        "feature_pooled_means": dict(zip(features, scaler.mean_.tolist())),
        "feature_pooled_std": dict(zip(features, scaler.scale_.tolist())),}

    with (output_dir / "analysis_config.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    # Print summary
    print(f"Complete cases: {len(data):,} / {original_count:,}")
    print(f"Excluded observations: {excluded_count:,}")
    print(f"Primary metric: {config.DISTANCE_METRIC}")

    print("\nAnnual dispersion:")
    print(yearly[["year", "n_abstracts", "mean_squared_distance", "mean_distance"]
                 ].round(4).to_string(index=False))

    print(f"\nSaved analysis tables and figures to: {output_dir}")

    return tables



# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """Set up command-line arguments for centroid analysis."""

    parser = argparse.ArgumentParser(
        description="Analyze within-year stylistic dispersion.")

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
        help="Override the centroid output directory.")

    return parser


# =============================================================================
# Main
# =============================================================================

def main(data=None, category=config.ARXIV_CATEGORY,
         input_path=None, output_dir=None):
    """
    Load feature data and run the centroid analysis.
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

    # Run centroid analysis
    print(f"Analyzing {len(data):,} abstracts...")
    return analyze_centroids(data, output_dir)


# Run from command line
if __name__ == "__main__":
    args = setup_parser().parse_args()

    main(
        category=args.category,
        input_path=args.input,
        output_dir=args.output)