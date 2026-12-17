"""
Description
-----------
Analyze linguistic and stylistic changes after LLM rewriting.

Compare 300 paired original and LLM-rewritten abstracts from 2019
using the same 15 linguistic features and preprocessing methods
as the historical corpus.

Examples
--------
Run independently with the fixed exam dataset:
    python -m src.07_LLM_analysis

Run with an alternative input file:
    python -m src.07_LLM_analysis --input path/to/rewritten_abstracts.csv

Run through master:
    python master.py --rewriting
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import json
from pathlib import Path
from importlib import import_module
import numpy as np
import pandas as pd
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Local imports
import config


# Reuse preprocessing and feature extraction from existing scripts
prepare = import_module("src.02_prepare_data")
feature_extraction = import_module("src.03_extract_features")

# =============================================================================
# PATHS
# =============================================================================

# Input dataset with original and LLM-rewritten abstracts
INPUT_PATH = config.REWRITTEN_PATH

# Historical feature data for validation and comparison
HISTORICAL_FEATURES_PATH = (
    config.OUTPUT_DIR
    / "features"
    / "quant"
    / "abstracts_features.csv")

# Historical centroid scaling parameters
SCALING_PATH = (
    config.OUTPUT_DIR
    / "centroid"
    / "quant"
    / "analysis_config.json")

# Output directory for rewriting analysis
OUTPUT_DIR = (
    config.OUTPUT_DIR
    / "rewriting"
    / "quant")


# =============================================================================
# Functions
# =============================================================================

def load_data(input_path=INPUT_PATH):
    """
    Load and validate the original and LLM-rewritten abstracts.
    """

    # Check that the input file exists
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}")

    # Load the paired abstracts
    print(f"Loading dataset: {input_path}")

    data = pd.read_csv(
        input_path,
        dtype={"id": str},
        keep_default_na=False,)

    # Validate required columns
    required = [
        "id",
        "year",
        "original_abstract",
        "rewritten_abstract",]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Validate sample size and unique IDs
    if len(data) != config.REWRITE_SAMPLE_SIZE:
        raise ValueError(
            f"Expected {config.REWRITE_SAMPLE_SIZE} abstracts, "
            f"found {len(data)}.")

    if data["id"].duplicated().any():
        raise ValueError("Duplicate abstract IDs found.")

    # Validate non-empty values
    for column in required:
        if data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty values found in {column}.")

    # Validate publication year
    if not data["year"].astype(str).eq(str(config.REWRITE_YEAR)).all():
        raise ValueError("Unexpected publication years found.")

    print(f"Loaded {len(data)} original–rewritten abstract pairs.")

    return data


def prepare_data(data):
    """
    Prepare original and LLM-rewritten abstracts for feature extraction.

    Apply the same text normalization and word-count definitions
    as the historical corpus, without filtering or resampling.
    """

    # Separate original and rewritten abstracts
    original = data[["id", "year", "original_abstract"]].rename(
        columns={"original_abstract": "abstract"})
    original["version"] = "original"

    rewritten = data[["id", "year", "rewritten_abstract"]].rename(
        columns={"rewritten_abstract": "abstract"})
    rewritten["version"] = "rewritten"

    # combine both versions into one dataset
    prepared = pd.concat([original, rewritten], ignore_index=True,)

    # Apply the historical normalization and word-count definitions
    prepared = prepare.normalize_text(prepared)
    prepared = prepare.count_words(prepared)

    print(f"Prepared {len(prepared)} text versions.")
    print(f"Original abstracts: {(prepared['version'] == 'original').sum()}")
    print(f"Rewritten abstracts: {(prepared['version'] == 'rewritten').sum()}")

    return prepared


def extract_rewriting_features(data):
    """
    Extract linguistic features from original and rewritten abstracts.

    Reuse the existing feature extraction pipeline to ensure
    identical profiler settings across both analyses.
    """

    # Extract features using the existing pipeline
    print(f"Extracting features from {len(data)} text versions...")

    result = feature_extraction.extract_features(data)

    # Validate extracted features
    features = list(config.FEATURES)
    missing = set(features) - set(result.columns)

    if missing:
        raise ValueError(
            f"Missing linguistic features: {sorted(missing)}")

    # Check for missing or infinite feature values
    feature_values = result[features].to_numpy(dtype=float)

    if np.isinf(feature_values).any():
        raise ValueError("Infinite feature values found.")

    missing_values = np.isnan(feature_values).sum()

    print(f"Extracted {len(features)} linguistic features.")
    print(f"Missing feature values: {missing_values}")

    return result


def validate_features(data):
    """
    Compare extracted features with the historical feature dataset.

    Verify that original abstracts produce the same linguistic
    feature values as in the historical analysis.
    """

    # Load historical feature data
    print("Validating original features against historical data...")

    historical = pd.read_csv(
        HISTORICAL_FEATURES_PATH,
        dtype={"id": str},)

    # Select original abstracts
    original = data[data["version"] == "original"].copy()

    # Select active linguistic features
    features = list(config.FEATURES)

    # Validate required historical columns
    missing = set(features) - set(historical.columns)

    if missing:
        raise ValueError(
            f"Missing historical features: {sorted(missing)}")

    # Match abstracts using their IDs
    comparison = original[["id", *features]].merge(
        historical[["id", *features]],
        on="id",
        how="left",
        suffixes=("_new", "_historical"),
        validate="one_to_one",
        indicator=True,)

    # Check that all original abstracts were found
    if not comparison["_merge"].eq("both").all():
        raise ValueError(
            "Some original abstracts were not found in historical data.")

    # Compare active feature values
    differences = []

    for feature in features:
        new = comparison[f"{feature}_new"].to_numpy(dtype=float)
        historical_values = comparison[
            f"{feature}_historical"].to_numpy(dtype=float)

        if not np.allclose(
            new,
            historical_values,
            rtol=1e-6,
            atol=1e-8,
            equal_nan=True,):

            differences.append(feature)

    if differences:
        raise ValueError(
            f"Feature mismatches found: {differences}")

    print(f"Validated {len(original)} original abstracts.")
    print(f"All {len(features)} features match historical values.")

    return data


def summarize_features(data):
    """
    Summarize linguistic features for original and rewritten abstracts.

    Calculate mean, median, standard deviation, and IQR
    using the unstandardized feature values.
    """

    # Calculate descriptive statistics for each version and feature
    rows = []

    for dimension, features in config.FEATURE_GROUPS.items():
        for feature in features:
            for version in ["original", "rewritten"]:

                values = data.loc[
                    data["version"] == version, feature]

                rows.append({
                    "dimension": dimension,
                    "feature": feature,
                    "version": version,
                    "n_valid": int(values.count()),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "sd": float(values.std()),
                    "iqr": float(
                        values.quantile(0.75) - values.quantile(0.25)),})

    summary = pd.DataFrame(rows)

    # Compare mean feature values between versions
    comparison = summary.pivot(
        index=["dimension", "feature"],
        columns="version",
        values="mean")

    comparison["mean_difference"] = (
        comparison["rewritten"] - comparison["original"])

    comparison["mean_change_pct"] = (
        100 * comparison["mean_difference"]
        / comparison["original"].replace(0, np.nan))

    comparison = comparison.reset_index()

    print("\nFeature summary:")
    print(comparison.round(4).to_string(index=False))

    return summary, comparison


def calculate_standardized_feature_changes(feature_comparison):
    """
    Calculate standardized changes in mean linguistic features.

    divide mean differences by historical pooled standard deviations.
    """

    # Load historical scaling parameters
    with open(SCALING_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Calculate standardized mean differences
    changes = feature_comparison.copy()

    changes["historical_sd"] = changes["feature"].map(metadata["feature_pooled_std"])

    if changes["historical_sd"].isna().any():
        raise ValueError("Missing historical standard deviations.")

    changes["standardized_difference"] = (changes["mean_difference"] / changes["historical_sd"])

    # Sort features by standardized change
    changes = changes.sort_values("standardized_difference").reset_index(drop=True)

    print("\nStandardized feature changes:")
    print(changes[["feature", "standardized_difference"]].round(4).to_string(index=False))

    return changes


def standardize_features(data):
    """
    Standardize linguistic features using historical pooled z-scores.

    Apply the same scaling parameters as the historical centroid
    analysis without fitting a new scaler.
    """

    # Load historical scaling parameters
    with open(SCALING_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Select the same linguistic features
    features = list(config.FEATURES)

    # Validate historical feature configuration
    if metadata["features"] != features:
        raise ValueError(
            "Historical feature order does not match current features.")

    # Load historical means and standard deviations
    means = np.array([
        metadata["feature_pooled_means"][feature]
        for feature in features])

    stds = np.array([
        metadata["feature_pooled_std"][feature]
        for feature in features])

    # Validate scaling parameters
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError("Invalid historical scaling parameters.")

    if (stds <= 0).any():
        raise ValueError("Historical standard deviations must be positive.")

    # Standardize original and rewritten abstracts
    values = data[features].to_numpy(dtype=float)

    matrix = (values - means) / stds

    print(f"Standardized {len(data)} text versions.")
    print(f"Reference: historical pooled corpus.")
    print(f"Features: {len(features)}")

    return matrix, features


def calculate_dispersion(data, matrix, features):
    """
    Calculate stylistic dispersion for original and rewritten abstracts.

    Use mean squared Euclidean distance to each group's centroid,
    following the historical centroid analysis.
    """

    # Keep only complete original-rewritten pairs
    complete = np.isfinite(matrix).all(axis=1)
    valid_ids = data.loc[complete].groupby("id")["version"].nunique()
    valid_ids = valid_ids[valid_ids == 2].index

    selected = data["id"].isin(valid_ids).to_numpy()
    data = data.loc[selected].reset_index(drop=True)
    matrix = matrix[selected]

    if data.empty:
        raise ValueError("No complete original-rewritten pairs remain.")

    # Calculate dispersion separately for each text version
    summary_rows = []
    distance_rows = []
    feature_rows = []

    for version in ["original", "rewritten"]:

        indices = np.flatnonzero(data["version"].to_numpy() == version)
        values = matrix[indices]

        # Calculate centroid and squared distances
        centroid = values.mean(axis=0)
        deviations = values - centroid
        squared_distances = np.sum(deviations ** 2, axis=1)

        # Calculate feature contributions
        feature_variances = np.mean(deviations ** 2, axis=0)

        summary_rows.append({
            "version": version,
            "n_abstracts": len(values),
            "mean_squared_distance": float(squared_distances.mean()),})

        for index, squared in zip(indices, squared_distances):
            distance_rows.append({
                "id": data.iloc[index]["id"],
                "version": version,
                "squared_distance_to_centroid": float(squared),})

        for feature, variance in zip(features, feature_variances):
            feature_rows.append({
                "version": version,
                "feature": feature,
                "within_group_variance": float(variance),})

    # Calculate percentage change in stylistic dispersion
    summary = pd.DataFrame(summary_rows)
    distances = pd.DataFrame(distance_rows)
    feature_dispersion = pd.DataFrame(feature_rows)

    original_dispersion = summary.loc[
        summary["version"] == "original",
        "mean_squared_distance"].iloc[0]

    rewritten_dispersion = summary.loc[
        summary["version"] == "rewritten",
        "mean_squared_distance"].iloc[0]

    percent_change = (
        100 * (rewritten_dispersion - original_dispersion)
        / original_dispersion)

    print("\nStylistic dispersion:")
    print(summary.round(4).to_string(index=False))
    print(f"Change after rewriting: {percent_change:+.2f}%")
    print(f"Complete pairs: {len(valid_ids)}")

    return summary, distances, feature_dispersion


def calculate_feature_dispersion_changes(feature_dispersion):
    """
    Calculate feature-level changes in stylistic dispersion.

    Negative values indicate reduced stylistic variation.
    """

    # Compare feature variances between text versions
    changes = feature_dispersion.pivot(
        index="feature",
        columns="version",
        values="within_group_variance")

    # Calculate changes in variance
    changes["variance_change"] = (
        changes["rewritten"] - changes["original"])

    changes["variance_change_pct"] = (
        100 * changes["variance_change"]
        / changes["original"].replace(0, np.nan))

    # Add linguistic dimensions
    dimensions = {
        feature: dimension
        for dimension, members in config.FEATURE_GROUPS.items()
        for feature in members}

    changes = changes.reset_index()
    changes.insert(1, "dimension", changes["feature"].map(dimensions))

    # Sort by contribution to dispersion change
    changes = changes.sort_values("variance_change").reset_index(drop=True)

    print("\nFeature dispersion changes:")
    print(changes[["feature", "variance_change", "variance_change_pct"]
        ].round(4).to_string(index=False))

    print(
        f"Total dispersion change: "
        f"{changes['variance_change'].sum():+.4f}")

    return changes



def bootstrap_dispersion(data, matrix, n_bootstrap=config.REWRITE_BOOTSTRAP_REPS):
    """
    Estimate uncertainty in the change in stylistic dispersion.

    Resample original-rewritten pairs and recalculate
    both group centroids in each bootstrap iteration.
    """

    # Keep only complete original-rewritten pairs
    complete = np.isfinite(matrix).all(axis=1)
    valid_ids = data.loc[complete].groupby("id")["version"].nunique()
    valid_ids = valid_ids[valid_ids == 2].index

    selected = data["id"].isin(valid_ids).to_numpy()
    data = data.loc[selected].copy()
    matrix = matrix[selected]

    # Match original and rewritten feature vectors by ID
    original = data["version"].eq("original").to_numpy()
    rewritten = data["version"].eq("rewritten").to_numpy()

    original_ids = data.loc[original, "id"].to_numpy()
    rewritten_ids = data.loc[rewritten, "id"].to_numpy()

    original_order = np.argsort(original_ids)
    rewritten_order = np.argsort(rewritten_ids)

    if not np.array_equal(
        original_ids[original_order],
        rewritten_ids[rewritten_order],):
        raise ValueError("Original and rewritten IDs do not match.")

    original_matrix = matrix[original][original_order]
    rewritten_matrix = matrix[rewritten][rewritten_order]

    # calculate dispersion around each group's centroid
    def dispersion(values):
        centroid = values.mean(axis=0)
        return np.mean(np.sum((values - centroid) ** 2, axis=1))

    # Bootstrap paired abstracts
    rng = np.random.default_rng(config.RANDOM_SEED)
    n = len(original_matrix)
    changes = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)

        original_dispersion = dispersion(original_matrix[indices])
        rewritten_dispersion = dispersion(rewritten_matrix[indices])

        changes[i] = (100 * (rewritten_dispersion - original_dispersion)
            / original_dispersion)

    # Calculate 95% bootstrap confidence interval
    ci_lower, ci_upper = np.percentile(changes, [2.5, 97.5])

    # Calculate observed percentage change
    observed = (100 * (dispersion(rewritten_matrix) - dispersion(original_matrix))
        / dispersion(original_matrix))

    summary = pd.DataFrame([{
        "n_pairs": n,
        "n_bootstrap": n_bootstrap,
        "percent_change": float(observed),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),}])

    print("\nBootstrap dispersion results:")
    print(summary.round(4).to_string(index=False))

    return summary


def compare_historical_centroids(data, matrix, features):
    """
    Compare original and rewritten centroids with historical yearly centroids.

    Calculate squared Euclidean distances using the same historical
    standardization and feature space as the main analysis.
    """

    # Load historical feature data
    historical = pd.read_csv(
        HISTORICAL_FEATURES_PATH,
        dtype={"id": str},)

    # Load historical scaling parameters
    with open(SCALING_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    means = np.array([
        metadata["feature_pooled_means"][feature]
        for feature in features])

    stds = np.array([
        metadata["feature_pooled_std"][feature]
        for feature in features])

    # Keep complete historical observations
    historical = historical.dropna(subset=features).copy()

    # Restrict comparison to study peirod
    historical = historical[
        historical["year"].between(config.START_YEAR, config.END_YEAR)].copy()

    # Standardize historical features using their original scaling
    historical_matrix = (historical[features].to_numpy(dtype=float) - means) / stds

    # Calculate historical yearly centroids
    historical_years = historical["year"].to_numpy(dtype=int)

    yearly_centroids = {
        year: historical_matrix[historical_years == year].mean(axis=0)
        for year in sorted(np.unique(historical_years))}

    # Keep the same complete pairs as in the dispersion analysis
    complete = np.isfinite(matrix).all(axis=1)
    valid_ids = data.loc[complete].groupby("id")["version"].nunique()
    valid_ids = valid_ids[valid_ids == 2].index

    selected = data["id"].isin(valid_ids).to_numpy()
    data = data.loc[selected].reset_index(drop=True)
    matrix = matrix[selected]

    # Calculate distances to historical centroids
    rows = []

    for version in ["original", "rewritten"]:

        values = matrix[data["version"].eq(version).to_numpy()]
        centroid = values.mean(axis=0)

        for year, historical_centroid in yearly_centroids.items():
            squared_distance = np.sum(
                (centroid - historical_centroid) ** 2)

            rows.append({
                "version": version,
                "historical_year": int(year),
                "squared_centroid_distance": float(squared_distance),})

    comparison = pd.DataFrame(rows)

    # Identify the closest historical year
    closest = comparison.loc[comparison.groupby("version")[
            "squared_centroid_distance"].idxmin()].reset_index(drop=True)

    print("\nDistances to historical yearly centroids:")
    print(comparison.round(4).to_string(index=False))

    print("\nClosest historical year:")
    print(closest.round(4).to_string(index=False))

    return comparison, closest


def bootstrap_centroid_shift(data, matrix, n_bootstrap=config.REWRITE_BOOTSTRAP_REPS):
    """
    Estimate uncertainty in distances to historical yearly centroids.

    Resample original-rewritten pairs and calculate confidence
    intervals for changes in historical centroid distances.
    """

    # Keep only complete original-rewritten pairs
    complete = np.isfinite(matrix).all(axis=1)
    valid_ids = data.loc[complete].groupby("id")["version"].nunique()
    valid_ids = valid_ids[valid_ids == 2].index

    selected = data["id"].isin(valid_ids).to_numpy()
    data = data.loc[selected].copy()
    matrix = matrix[selected]

    # Match original and rewritten feature vectors by ID
    original = data["version"].eq("original").to_numpy()
    rewritten = data["version"].eq("rewritten").to_numpy()

    original_ids = data.loc[original, "id"].to_numpy()
    rewritten_ids = data.loc[rewritten, "id"].to_numpy()

    original_order = np.argsort(original_ids)
    rewritten_order = np.argsort(rewritten_ids)

    if not np.array_equal(
        original_ids[original_order],
        rewritten_ids[rewritten_order],):
        raise ValueError("Original and rewritten IDs do not match.")

    original_matrix = matrix[original][original_order]
    rewritten_matrix = matrix[rewritten][rewritten_order]

    # Load historical features and scaling parameters
    historical = pd.read_csv(
        HISTORICAL_FEATURES_PATH,
        dtype={"id": str},)

    with open(SCALING_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata["features"]

    means = np.array([
        metadata["feature_pooled_means"][feature]
        for feature in features])

    stds = np.array([
        metadata["feature_pooled_std"][feature]
        for feature in features])

    historical = historical.dropna(subset=features).copy()
    historical = historical[
        historical["year"].between(config.START_YEAR, config.END_YEAR)].copy()

    historical_matrix = (historical[features].to_numpy(dtype=float) - means) / stds

    # calculate historical reference centroids
    years = historical["year"].to_numpy(dtype=int)

    yearly_centroids = {
        year: historical_matrix[years == year].mean(axis=0)
        for year in sorted(np.unique(years))}

    # Bootstrap paired abstracts
    rng = np.random.default_rng(config.RANDOM_SEED)
    n = len(original_matrix)
    rows = []

    for year, reference_centroid in yearly_centroids.items():

        changes = np.empty(n_bootstrap)

        for i in range(n_bootstrap):
            indices = rng.integers(0, n, size=n)

            original_centroid = original_matrix[indices].mean(axis=0)
            rewritten_centroid = rewritten_matrix[indices].mean(axis=0)

            original_distance = np.sum(
                (original_centroid - reference_centroid) ** 2)

            rewritten_distance = np.sum(
                (rewritten_centroid - reference_centroid) ** 2)

            changes[i] = rewritten_distance - original_distance

        # Calculate observed distance change
        observed = (np.sum((rewritten_matrix.mean(axis=0) - reference_centroid) ** 2)
            - np.sum((original_matrix.mean(axis=0) - reference_centroid) ** 2))

        # Calculate 95% confidence interval
        ci_lower, ci_upper = np.percentile(changes, [2.5, 97.5])

        rows.append({
            "historical_year": int(year),
            "distance_change": float(observed),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "closer_after_rewriting": bool(ci_upper < 0),})

    summary = pd.DataFrame(rows)

    print("\nBootstrap historical centroid shifts:")
    print(summary.round(4).to_string(index=False))

    return summary



def plot_results(standardized_changes, feature_dispersion_changes,
                 dispersion, bootstrap, historical_comparison,
                 centroid_bootstrap, output_dir=OUTPUT_DIR):
    """
    Visualize linguistic changes, stylistic dispersion,
    historical centroid distances, and robustness results.
    """

    # Create figure directory
    figure_dir = Path(output_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # standardized linguistic feature changes
    changes = standardized_changes.sort_values(
        "standardized_difference")

    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)

    ax.barh(
        changes["feature"],
        changes["standardized_difference"])

    ax.axvline(0, color="black", linewidth=1)

    ax.set(
        xlabel="Mean difference / historical standard deviation",
        ylabel="Linguistic feature",
        title="Standardized linguistic changes after LLM rewriting")

    ax.grid(axis="x", alpha=0.25)

    fig.savefig(figure_dir / "feature_mean_changes.png", dpi=180)
    plt.close(fig)


    # Feature contributions to stylistic dispersion
    changes = feature_dispersion_changes.sort_values(
        "variance_change")

    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)

    ax.barh(
        changes["feature"],
        changes["variance_change"])

    ax.axvline(0, color="black", linewidth=1)

    ax.set(
        xlabel="Change in standardized feature variance",
        ylabel="Linguistic feature",
        title="Feature contributions to changes in stylistic dispersion")

    ax.grid(axis="x", alpha=0.25)

    fig.savefig(figure_dir / "feature_dispersion_changes.png", dpi=180)
    plt.close(fig)


    # Stylistic dispersion
    versions = ["original", "rewritten"]

    values = [
        dispersion.loc[
            dispersion["version"] == version,
            "mean_squared_distance"].iloc[0]
        for version in versions]

    # Bootstrap results
    change = bootstrap["percent_change"].iloc[0]
    lower = bootstrap["ci_lower"].iloc[0]
    upper = bootstrap["ci_upper"].iloc[0]

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)

    ax.bar(["Original", "LLM-rewritten"],values)

    ax.set(
        ylabel="Mean squared Euclidean distance",
        title="Stylistic dispersion before and after LLM rewriting")

    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", alpha=0.25)

    # Place statistical results below the title
    fig.suptitle(
        f"Change: {change:+.1f}% "
        f"(95% CI: {lower:+.1f}% to {upper:+.1f}%)",
        fontsize=10, y=1.04)

    fig.savefig(figure_dir / "stylistic_dispersion.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


    # 4. Distance to historical yearly centroids
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    for version, group in historical_comparison.groupby("version"):

        group = group.sort_values("historical_year")

        ax.plot(
            group["historical_year"],
            group["squared_centroid_distance"],
            marker="o",
            linewidth=2,
            label=version.capitalize())

    ax.set(
        xlabel="Historical publication year",
        ylabel="Squared Euclidean centroid distance",
        title="Distance to historical yearly centroids")

    ax.set_xticks(sorted(historical_comparison["historical_year"].unique()))

    ax.grid(alpha=0.25)
    ax.legend(title="Text version")

    fig.savefig(figure_dir / "historical_centroid_distances.png", dpi=180)
    plt.close(fig)


    # 5. Bootstrap confidence intervals for historical centroid shifts
    shifts = centroid_bootstrap.sort_values("historical_year")

    # Calculate asymmetric confidence interval lengths
    lower_errors = (shifts["distance_change"] - shifts["ci_lower"])

    upper_errors = (shifts["ci_upper"] - shifts["distance_change"])

    errors = np.array([lower_errors, upper_errors])

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    ax.errorbar(
        shifts["historical_year"],
        shifts["distance_change"],
        yerr=errors,
        fmt="o-",
        capsize=4,
        linewidth=1.5)

    ax.axhline(0, color="black", linestyle="--", linewidth=1)

    ax.set(
        xlabel="Historical publication year",
        ylabel="Change in squared centroid distance",
        title="Historical centroid shifts with 95% bootstrap intervals")

    ax.set_xticks(shifts["historical_year"])
    ax.grid(alpha=0.25)

    fig.savefig(figure_dir / "historical_centroid_shift_ci.png", dpi=180)
    plt.close(fig)



def save_results(features, feature_summary, feature_comparison,
                 standardized_changes, dispersion, distances,
                 feature_dispersion, feature_dispersion_changes,
                 bootstrap, historical_comparison, closest,
                 centroid_bootstrap, output_dir=OUTPUT_DIR):
    """
    Save feature data and analysis results as CSV files.
    """

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect analysis tables
    tables = {
        "rewriting_features": features,
        "feature_summary": feature_summary,
        "feature_comparison": feature_comparison,
        "standardized_feature_changes": standardized_changes,
        "dispersion_summary": dispersion,
        "abstract_distances": distances,
        "feature_dispersion": feature_dispersion,
        "feature_dispersion_changes": feature_dispersion_changes,
        "bootstrap_dispersion": bootstrap,
        "historical_centroid_distances": historical_comparison,
        "closest_historical_year": closest,
        "bootstrap_centroid_shift": centroid_bootstrap,}

    # Save tables as CSV files
    for filename, table in tables.items():
        table.to_csv(
            output_dir / f"{filename}.csv",
            index=False,)

    print(f"\nSaved {len(tables)} analysis tables to: {output_dir}")

# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """
    Set up command-line arguments for the LLM rewriting analysis.
    """

    parser = argparse.ArgumentParser(
        description="Analyze stylistic changes after LLM rewriting.")

    # Optional input and output paths
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Path to the original and rewritten abstracts CSV.",)

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for analysis tables and figures.",)

    return parser

# =============================================================================
# Main
# =============================================================================

def main(input_path=INPUT_PATH, output_dir=OUTPUT_DIR):
    """
    Run the complete LLM rewriting analysis.
    """

    # Load and prepare original-rewritten pairs
    data = load_data(input_path)
    data = prepare_data(data)

    # Extract linguistic features
    data = extract_rewriting_features(data)

    # validate
    data = validate_features(data)

    # Keep only complete original-rewritten pairs
    features = list(config.FEATURES)

    complete = np.isfinite(data[features].to_numpy(dtype=float)).all(axis=1)

    valid_ids = data.loc[complete].groupby("id")["version"].nunique()
    valid_ids = valid_ids[valid_ids == 2].index

    data = data[data["id"].isin(valid_ids)].reset_index(drop=True)

    if data.empty:
        raise ValueError("No complete original-rewritten pairs remain.")

    print(f"Complete pairs retained: {len(valid_ids)}")

    # Summarize unstandardized linguistic features
    feature_summary, feature_comparison = summarize_features(data)

    # Calculate standardized feature changes
    standardized_changes = calculate_standardized_feature_changes(
        feature_comparison)

    # Standardize features using historical scaling parameters
    matrix, features = standardize_features(data)

    # Calculate stylistic dispersion
    dispersion, distances, feature_dispersion = calculate_dispersion(
        data, matrix, features)

    # Calculate feature contributions to dispersion changes
    feature_dispersion_changes = calculate_feature_dispersion_changes(
        feature_dispersion)

    # Estimate uncertainty using paired bootstrap
    bootstrap = bootstrap_dispersion(data, matrix)

    # Compare with historical yearly centroids
    historical_comparison, closest = compare_historical_centroids(
        data, matrix, features)

    # Bootstrap changes in historical centroid distances
    centroid_bootstrap = bootstrap_centroid_shift(data, matrix)

    # Save analysis tables
    save_results(
        data, feature_summary, feature_comparison,
        standardized_changes, dispersion, distances,
        feature_dispersion, feature_dispersion_changes,
        bootstrap, historical_comparison, closest,
        centroid_bootstrap, output_dir,)

    # Generate figures
    plot_results(
        standardized_changes, feature_dispersion_changes,
        dispersion, bootstrap, historical_comparison,
        centroid_bootstrap, output_dir,)

    print("\nLLM rewriting analysis completed.")
    print(f"Results saved to: {output_dir}")

    return data


if __name__ == "__main__":

    args = setup_parser().parse_args()

    main(
        input_path=args.input,
        output_dir=args.output,)