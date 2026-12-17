"""
Description
-----------
Perform statistical analyses of stylistic homogenization in academic
abstracts over time.

Use centroid distances calculated in 05_centroid_analysis.py to test
differences in within-year stylistic dispersion across publication years.

The analysis includes Welch ANOVA, consecutive-year Welch t-tests with
Holm correction, linear trend analysis, permutation testing, and
robustness analyses.

Mean squared Euclidean distance is used as the primary measure of
stylistic dispersion.


Examples
--------
Run independently:
    python -m src.06_statistical_analysis

Run another category:
    python -m src.06_statistical_analysis --category math.CO

Run through master:
    python master.py --statistics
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
from scipy.stats import linregress, ttest_ind
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
import json

# Local imports
import config


# =============================================================================
# PATHS
# =============================================================================

def get_paths(category):
    """Return input and output paths for statistical analysis."""

    if category not in config.CATEGORY_DIRS:
        raise ValueError(f"Unknown category: {category}")

    category_dir = config.CATEGORY_DIRS[category]

    input_dir = (
        config.OUTPUT_DIR
        / "centroid"
        / category_dir)

    output_dir = (
        config.OUTPUT_DIR
        / "statistics"
        / category_dir)

    return input_dir, output_dir

# =============================================================================
# Functions
# =============================================================================

def load_data(input_dir):
    """
    Load and validate centroid results for statistical analysis.
    """

    # Validate the feature selection used in centroid analysis
    config_path = input_dir / "analysis_config.json"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Centroid configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    historical_features = metadata["features"]
    features = list(config.FEATURES)

    if historical_features != features:
        raise ValueError(
            "Centroid features do not match the active configuration. "
            "Rerun 05_centroid_analysis.py.")

    # Define required input files
    files = {
        "distances": "abstract_distances.csv",
        "yearly": "yearly_dispersion.csv",
        "robustness": "robustness_yearly_dispersion.csv",}

    # Load centroid analysis results
    data = {}

    for name, filename in files.items():
        path = input_dir / filename

        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

        data[name] = pd.read_csv(path)

    distances = data["distances"]
    yearly = data["yearly"]
    robustness = data["robustness"]

    # Validate required columns
    required = {
        "distances": {"year", "squared_distance_to_centroid"},
        "yearly": {"year", "n_abstracts", "mean_squared_distance"},
        "robustness": {"scenario", "year", "mean_squared_distance"},}

    for name, columns in required.items():
        missing = sorted(columns - set(data[name].columns))

        if missing:
            raise ValueError(f"Missing columns in {files[name]}: {missing}")

        if data[name].empty:
            raise ValueError(f"Input file is empty: {files[name]}")


    # Compare individual distances with yearly summaries
    calculated = distances.groupby("year").agg(
        n_calculated=("squared_distance_to_centroid", "size"),
        mean_calculated=("squared_distance_to_centroid", "mean")).reset_index()

    comparison = yearly.merge(
        calculated, on="year", how="outer", validate="one_to_one",
        indicator=True)

    # Sort input tables chronologically
    distances = distances.sort_values("year").reset_index(drop=True)
    yearly = yearly.sort_values("year").reset_index(drop=True)
    robustness = robustness.sort_values(["scenario", "year"]).reset_index(drop=True)

    return distances, yearly, robustness



def run_anova(distances):
    """
    Perform Welch ANOVA on squared centroid distances.

    Test whether mean stylistic dispersion differs across years.
    """

    # Group squared distances by publication year
    years = sorted(distances["year"].unique())

    groups = [
        distances.loc[distances["year"] == year, "squared_distance_to_centroid"
        ].to_numpy(dtype=float) for year in years]

    # Perform Welch ANOVA
    result = anova_oneway(groups, use_var="unequal", welch_correction=True)

    # Summarize statistical results
    summary = pd.DataFrame([{
        "test": "Welch ANOVA",
        "outcome": "squared_distance_to_centroid",
        "n_years": len(years),
        "n_abstracts": sum(len(group) for group in groups),
        "f_statistic": float(result.statistic),
        "df_numerator": float(result.df_num),
        "df_denominator": float(result.df_denom),
        "p_value": float(result.pvalue),}])

    return summary



def run_welch_ttests(distances):
    """
    Perform Welch t-tests between consecutive publication years.

    Apply Holm correction for multiple comparisons.
    """

    # Identify consecutive years
    years = sorted(distances["year"].unique())
    results = []

    # Compare squared centroid distances between years
    for previous_year, year in zip(years[:-1], years[1:]):
        previous = distances.loc[
            distances["year"] == previous_year, "squared_distance_to_centroid"
        ].to_numpy(dtype=float)

        current = distances.loc[
            distances["year"] == year, "squared_distance_to_centroid"
        ].to_numpy(dtype=float)

        # Perform Welch t-test
        test = ttest_ind(current, previous, equal_var=False)

        # Calculate mean difference and percentage change
        previous_mean = previous.mean()
        current_mean = current.mean()

        mean_difference = current_mean - previous_mean
        percent_change = (
            100 * mean_difference / previous_mean
            if previous_mean != 0 else np.nan)

        results.append({
            "previous_year": int(previous_year),
            "year": int(year),
            "n_previous": len(previous),
            "n_current": len(current),
            "mean_previous": float(previous_mean),
            "mean_current": float(current_mean),
            "mean_difference": float(mean_difference),
            "percent_change": float(percent_change),
            "t_statistic": float(test.statistic),
            "p_value": float(test.pvalue),})

    # Apply Holm correction across all comparisons
    summary = pd.DataFrame(results)
    summary["p_value_holm"] = multipletests(summary["p_value"], method="holm")[1]
    summary["significant_holm"] = summary["p_value_holm"] < 0.05

    return summary



def calculate_linear_trend(yearly):
    """
    Estimate the linear trend in annual stylistic dispersion.
    """

    # Sort annual dispersion chronologically
    yearly = yearly.sort_values("year")

    years = yearly["year"].to_numpy(dtype=float)
    values = yearly["mean_squared_distance"].to_numpy(dtype=float)

    # Center years at the beginning of the observation period
    x = years - years.min()

    # Estimate the linear trend
    result = linregress(x, values)

    # Calculate absolute and relative changes
    start_value = values[0]
    end_value = values[-1]

    absolute_change = end_value - start_value
    percent_change = (
        100 * absolute_change / start_value
        if start_value != 0 else np.nan)

    # Summarize regression results
    summary = pd.DataFrame([{
        "start_year": int(years[0]),
        "end_year": int(years[-1]),
        "n_years": len(years),
        "slope_per_year": float(result.slope),
        "intercept": float(result.intercept),
        "r_squared": float(result.rvalue ** 2),
        "start_value": float(start_value),
        "end_value": float(end_value),
        "absolute_change": float(absolute_change),
        "percent_change": float(percent_change),}])

    return summary


def run_permutation_test(yearly):
    """
    Test whether annual stylistic dispersion follows a negative trend.

    Permute yearly dispersion values while keeping years fixed.
    """

    # Sort annual dispersion chronologically
    yearly = yearly.sort_values("year")

    years = yearly["year"].to_numpy(dtype=float)
    values = yearly["mean_squared_distance"].to_numpy(dtype=float)

    # Center years for slope calculation
    x = years - years.mean()
    denominator = np.sum(x ** 2)

    # Calculate observed trend slope
    observed_slope = np.sum(x * values) / denominator

    # Generate permutation distribution of slopes
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_permutations = config.STAT_PERMUTATION_REPS
    permutation_slopes = np.empty(n_permutations)

    for i in range(n_permutations):
        permuted = rng.permutation(values)
        permutation_slopes[i] = np.sum(x * permuted) / denominator

    # Calculate one-sided p-value for decreasing dispersion
    p_value = (1 + np.sum(permutation_slopes <= observed_slope)) / (n_permutations + 1)

    # Summarize permutation results
    summary = pd.DataFrame([{
        "n_permutations": n_permutations,
        "observed_slope": float(observed_slope),
        "permutation_p_value": float(p_value),
        "alternative": "decreasing",}])

    return summary


def analyze_robustness(robustness):
    """
    Evaluate temporal trends across robustness scenarios.

    Calculate linear trends and permutation tests for each scenario.
    """

    results = []

    # Analyze yearly dispersion for each robustness scenario
    for scenario, group in robustness.groupby("scenario"):
        group = group.sort_values("year")

        # Calculate linear trend and permutation test
        trend = calculate_linear_trend(group)
        permutation = run_permutation_test(group)

        # Combine statistical results
        summary = trend.copy()
        summary["scenario"] = scenario
        summary["n_features"] = int(group["n_features"].iloc[0])
        summary["permutation_p_value"] = permutation["permutation_p_value"].iloc[0]
        summary["n_permutations"] = permutation["n_permutations"].iloc[0]

        results.append(summary)

    return pd.concat(results, ignore_index=True)


def plot_statistical_results(yearly, trend, robustness_results, output_dir):
    """
    Plot the linear trend and robustness results.

    Visualize annual squared dispersion and changes across scenarios.
    """

    # Create figure directory
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Prepare annual dispersion and regression estimates
    yearly = yearly.sort_values("year")
    years = yearly["year"].to_numpy(dtype=float)
    values = yearly["mean_squared_distance"].to_numpy(dtype=float)

    slope = trend["slope_per_year"].iloc[0]
    intercept = trend["intercept"].iloc[0]
    fitted = intercept + slope * (years - years.min())

    # Plot observed dispersion and linear trend
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)

    ax.plot(years, values, marker="o", linewidth=2,
            label="Observed dispersion")
    ax.plot(years, fitted, linestyle="--", linewidth=2,
            label="Linear trend")

    ax.set(
        xlabel="Submission year",
        ylabel="Mean squared Euclidean distance",
        title="Linear trend in within-year stylistic dispersion")

    ax.set_xticks(years.astype(int))
    ax.grid(alpha=0.25)
    ax.legend()

    fig.savefig(figure_dir / "linear_trend.png", dpi=180)
    plt.close(fig)

    # Prepare percentage changes for robustness scenarios
    scenarios = robustness_results.sort_values("percent_change")

    # Plot robustness results
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)

    ax.barh(scenarios["scenario"], scenarios["percent_change"])
    ax.axvline(0, color="black", linewidth=1)

    ax.set(
        xlabel="Change in mean squared distance (%)",
        title="Robustness of stylistic dispersion trends")

    ax.grid(axis="x", alpha=0.25)

    fig.savefig(figure_dir / "robustness_trends.png", dpi=180)
    plt.close(fig)



def analyze_statistics(distances, yearly, robustness, output_dir):
    """
    Run statistical analyses of within-year stylistic dispersion.

    Includes Welch ANOVA, pairwise Welch t-tests, linear trends,
    permutation testing, and robustness analyses.
    """

    # Perform Welch ANOVA and consecutive-year t-tests
    anova = run_anova(distances)
    ttests = run_welch_ttests(distances)

    # Calculate the primary linear trend and permutation test
    trend = calculate_linear_trend(yearly)
    permutation = run_permutation_test(yearly)

    # Combine trend and permutation results
    trend["permutation_p_value"] = permutation["permutation_p_value"].iloc[0]
    trend["n_permutations"] = permutation["n_permutations"].iloc[0]
    
    # Record the number of linguistic features
    trend["n_features"] = len(config.FEATURES)
    anova["n_features"] = len(config.FEATURES)
    ttests["n_features"] = len(config.FEATURES)

    # Evaluate robustness scenarios
    robustness_results = analyze_robustness(robustness)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save statistical results
    tables = {
        "anova_results": anova,
        "welch_ttests": ttests,
        "trend_results": trend,
        "robustness_trends": robustness_results,}

    for filename, table in tables.items():
        table.to_csv(output_dir / f"{filename}.csv", index=False)

    # Generate statistical figures
    plot_statistical_results(yearly, trend, robustness_results, output_dir)

    # Print statistical summary
    print("\nWelch ANOVA:")
    print(anova.round(5).to_string(index=False))

    print("\nConsecutive-year Welch t-tests:")
    print(ttests[
        ["previous_year", "year", "mean_difference",
         "p_value", "p_value_holm", "significant_holm"]].round(5).to_string(index=False))

    print("\nLinear trend and permutation test:")
    print(trend[
        ["slope_per_year", "r_squared", "percent_change",
         "permutation_p_value"]].round(5).to_string(index=False))

    print("\nRobustness trends:")
    print(robustness_results[
        ["scenario", "slope_per_year", "percent_change",
         "permutation_p_value"]].round(5).to_string(index=False))

    print(f"\nSaved statistical results to: {output_dir}")

    return tables



# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """Set up command-line arguments for statistical analysis."""

    parser = argparse.ArgumentParser(
        description="Run statistical tests of stylistic homogenization.")

    # Select arXiv category
    parser.add_argument(
        "--category", choices=tuple(config.CATEGORY_DIRS),
        default=config.ARXIV_CATEGORY,
        help="arXiv category to analyze.")

    # Optional input and output directories
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Override the centroid input directory.")

    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override the statistical output directory.")

    return parser


# =============================================================================
# Main
# =============================================================================

def main(data=None, category=config.ARXIV_CATEGORY,
         input_dir=None, output_dir=None):
    """
    Load centroid results and run statistical analyses.
    """

    # Resolve category-specific paths
    default_input, default_output = get_paths(category)
    input_dir = Path(input_dir) if input_dir is not None else default_input
    output_dir = Path(output_dir) if output_dir is not None else default_output

    # Load centroid results if not provided
    if data is None:
        print(f"Loading centroid results: {input_dir}")
        distances, yearly, robustness = load_data(input_dir)
    else:
        distances, yearly, robustness = data

    # Run statistical analyses
    print(f"Analyzing {len(distances):,} abstract distances...")

    return analyze_statistics(distances, yearly, robustness, output_dir)


# Run from command line
if __name__ == "__main__":
    args = setup_parser().parse_args()

    main(
        category=args.category,
        input_dir=args.input,
        output_dir=args.output)