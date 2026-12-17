"""
Description
-----------
Generate the final figures presented in the report.

Use saved results from the feature, centroid, statistical,
and LLM rewriting analyses.


Examples
--------
Run independently:
    python -m src.09_report_figures

Run through master (after integration):
    python master.py --figures
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors, font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import t

# Local imports
import config


# =============================================================================
# Paths
# =============================================================================

# Directory corresponding to the historical corpus
CATEGORY_DIR = config.CATEGORY_DIRS[config.ARXIV_CATEGORY]

# Feature analysis results
ANALYSIS_DIR = (
    config.OUTPUT_DIR
    / "analysis"
    / CATEGORY_DIR)

# Centroid analysis results
CENTROID_DIR = (
    config.OUTPUT_DIR
    / "centroid"
    / CATEGORY_DIR)

# Statistical analysis results
STATS_DIR = (
    config.OUTPUT_DIR
    / "statistics"
    / CATEGORY_DIR)

# LLM rewriting results
INPUT_DIR = (
    config.OUTPUT_DIR
    / "rewriting"
    / CATEGORY_DIR)

FEATURE_CHANGES_PATH = (INPUT_DIR / "standardized_feature_changes.csv")
CENTROID_DISTANCES_PATH = (INPUT_DIR / "historical_centroid_distances.csv")

# Output directory for report figures
OUTPUT_DIR = config.OUTPUT_DIR / "figures"


# =============================================================================
# Plotting configuration
# =============================================================================

# Feature groups and study period
FEATURES = config.FEATURE_GROUPS
YEARS = list(range(config.START_YEAR, config.END_YEAR + 1))

# General plot colours
INK = "#252B32"
MUTED = "#515B64"
GRID = "#DCE1E6"

# Stylistic dispersion colours
COLOUR = "#166A78"
TREND = "#914F75"

# Dimension colours
COLOURS = {
    "lexical": "#166A78",
    "structural": "#3C5C92",
    "grammatical": "#914F75",
    "punctuation": "#B66B39"}

# Feature labels
LABELS = {
    "mattr": "MATTR",
    "content_word_ratio": "Content-word ratio",
    "mean_word_length": "Mean word length",
    "mean_sentence_length": "Mean sentence length",
    "mean_dependency_length": "Mean dependency length",
    "lexical_overlap": "Lexical overlap",
    "noun_ratio": "Noun ratio",
    "verb_ratio": "Verb ratio",
    "adjective_ratio": "Adjective ratio",
    "passive_rate": "Passive rate",
    "first_person_pronoun_rate": "First-person pronoun rate",
    "pos_ngram_entropy": "POS bigram entropy",
    "comma_rate": "Comma rate",
    "dash_rate": "Dash rate",
    "parenthesis_rate": "Parenthesis rate"}

# Feature-specific line styles
STYLES = [
    "-",
    "--",
    ":",
    "-.",
    (0, (5, 2, 1, 2)),
    (0, (2, 2))]

# Rewriting experiment colours
ORIGINAL_COLOR = "#41464C"
REWRITTEN_COLOR = "#CE4046"

# Feature units
UNITS = {
    "mattr": "MATTR",
    "mean_word_length": "Characters per word",
    "mean_sentence_length": "Words per sentence",
    "mean_dependency_length": "Token distance",
    "pos_ngram_entropy": "Bits",
    "comma_rate": "Per 100 valid words",
    "dash_rate": "Per 100 valid words",
    "parenthesis_rate": "Per 100 valid words"}

# Labels for descriptive feature plots
DESCRIPTIVE_LABELS = {
    "mattr": "Lexical diversity (MATTR)",
    "mean_sentence_length": "Mean sentence length",
    "mean_dependency_length": "Mean dependency length",
    "first_person_pronoun_rate": "First-person pronoun rate"}

# Robustness scenario labels
ROBUSTNESS_LABELS = {
    "primary": "Primary specification",
    "length_adjusted": "Text-length adjustment",
    "equal_dimension_weights": "Equal dimension weighting",
    "without_pos_bigram_entropy": "Without POS bigram entropy",
    "without_dash_rate": "Without dash rate"}

# Figure resolution
DPI = 320


# =============================================================================
# Data loading, validation, save functions
# =============================================================================

def read_table(path, columns, keys):
    """
    Load a saved analysis table and validate its required columns and keys.
    """
    data = pd.read_csv(path)
    
    if data.empty or not set(columns).issubset(data.columns):
        raise ValueError(f"Empty or incomplete input: {path}")
    if data[list(columns)].isna().any().any() or data.duplicated(keys).any():
        raise ValueError(f"Missing values or duplicate keys: {path}")
    numeric = data[list(columns)].select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"Non-finite values: {path}")
    
    return data.sort_values(keys).reset_index(drop=True)


def validate_grid(data, key, members):
    """
    Require one observation for every expected year and group member.
    """
    
    expected = {(year, member) for year in YEARS for member in members}
    
    if set(zip(data.year, data[key])) != expected or len(data) != len(expected):
        raise ValueError(f"Unexpected year/{key} combinations")


def load_feature_changes(path=FEATURE_CHANGES_PATH):
    """
    Load and validate standardized feature changes.
    """
    data = pd.read_csv(path)
    
    required = {"feature", "standardized_difference"}
    
    if not required.issubset(data.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(data.columns))}")

    feature_to_dimension = {
        feature: dimension
        for dimension, members in config.FEATURE_GROUPS.items()
        for feature in members}
    
    data["dimension"] = data["feature"].map(feature_to_dimension)
    if data["dimension"].isna().any():
        raise ValueError(f"Unknown features: {data.loc[data.dimension.isna(), "feature"].tolist()}")
    if data["feature"].duplicated().any():
        raise ValueError("Duplicated feature rows in standardized_feature_changes.csv")
    
    data["feature_label"] = data["feature"].map(LABELS).fillna(data["feature"])
    data["color"] = data["dimension"].map(COLOURS)
    
    data["standardized_difference"] = pd.to_numeric(data["standardized_difference"], errors="raise")
    if not np.isfinite(data["standardized_difference"]).all():
        raise ValueError("Non-finite standardized feature differences")
    return data


def load_centroid_distances(path=CENTROID_DISTANCES_PATH):
    """
    Load and validate distances to historical centroids.
    """
    data = pd.read_csv(path)
    
    required = {"version", "historical_year", "squared_centroid_distance"}
    
    if not required.issubset(data.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(data.columns))}")
    
    data = data.loc[data["version"].isin(["original", "rewritten"])].copy()
    
    if data.duplicated(["version", "historical_year"]).any():
        raise ValueError("Duplicate centroid-distance rows")
    
    pivot = data.pivot(index="historical_year", columns="version", values="squared_centroid_distance")
    
    if {"original", "rewritten"} - set(pivot.columns) or pivot.isna().any().any():
        raise ValueError("Original and rewritten must have distances for all the same reference years")
    if not np.isfinite(pivot.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite centroid distances")
    if (pivot.to_numpy(dtype=float) < 0).any():
        raise ValueError("Squared centroid distances cannot be negative")
    
    return data.sort_values(["version", "historical_year"]).reset_index(drop=True)


def load_results():
    """
    Read existing outputs and verify agreement between analysis stages.
    """

    # Load annual dispersion
    yearly = read_table(CENTROID_DIR / "yearly_dispersion.csv",
        ["year", "n_abstracts", "mean_squared_distance"], ["year"])
    
    if yearly.year.tolist() != YEARS:
        raise ValueError("Historical years do not match config")


    #calculate approximate confidence intervals
    distances = read_table(CENTROID_DIR / "abstract_distances.csv",
        ["year", "row_index", "squared_distance_to_centroid"], ["year", "row_index"])
    
    ci = distances.groupby("year").squared_distance_to_centroid.agg(
        n="size", mean="mean", sd="std").reset_index()
    
    yearly = yearly.merge(ci, on="year", validate="one_to_one", how="outer")
    
    if (yearly.isna().any().any() or (yearly.n < 2).any()
            or not np.allclose(yearly["mean"], yearly.mean_squared_distance)
            or not (yearly.n == yearly.n_abstracts).all()):
        raise ValueError("Individual distances do not reproduce annual results")
    
    half = t.ppf(0.975, yearly.n - 1) * yearly.sd / np.sqrt(yearly.n)
    
    yearly["ci_lower"] = yearly.mean_squared_distance - half
    yearly["ci_upper"] = yearly.mean_squared_distance + half


    # Load and validate the OLS trend
    trend = read_table(STATS_DIR / "trend_results.csv",
        ["intercept", "slope_per_year"], ["intercept", "slope_per_year"])
    
    if len(trend) != 1:
        raise ValueError("Expected one primary trend")
    
    fit = trend.intercept.iloc[0] + trend.slope_per_year.iloc[0] * (yearly.year - YEARS[0])
    
    if not np.allclose(fit, np.polyval(np.polyfit(yearly.year - YEARS[0],
            yearly.mean_squared_distance, 1), yearly.year - YEARS[0])):
        raise ValueError("Saved OLS trend does not match annual dispersion")


    # Load feature and dimension contributions
    individual = read_table(CENTROID_DIR / "feature_dispersion_by_year.csv",
        ["year", "dimension", "feature", "within_year_variance"], ["year", "feature"])
   
    individual = individual.rename(columns={
        "within_year_variance": "standardized_within_year_variance",})
   
    dim = read_table(CENTROID_DIR / "dimension_dispersion.csv",
        ["year", "dimension", "mean_squared_distance", "mean_squared_per_feature"],
        ["year", "dimension"])
   
    dim = dim.rename(columns={"mean_squared_distance": "dimension_sum_variance",
        "mean_squared_per_feature": "dimension_mean_variance",})

    # Load descriptive feature statistics
    descriptive = read_table(ANALYSIS_DIR / "yearly_feature_summary.csv",
        ["year", "dimension", "feature", "mean", "sd", "n_valid"], ["year", "feature"])

    # Validate feature and dimension contributions
    mapping = {feature: dimension for dimension, members in FEATURES.items()
               for feature in members}
    
    for frame in (individual, descriptive):
        validate_grid(frame, "feature", config.FEATURES)
        if not frame.feature.map(mapping).eq(frame.dimension).all():
            raise ValueError("Feature dimensions do not match config")
    
    validate_grid(dim, "dimension", FEATURES)
    grouped = individual.groupby(["year", "dimension"]).standardized_within_year_variance
    expected = grouped.agg(["sum", "mean"])
    actual = dim.set_index(["year", "dimension"]).loc[expected.index]
    
    if not np.allclose(expected, actual[["dimension_sum_variance", "dimension_mean_variance"]]):
        raise ValueError("Feature and dimension variances disagree")
    
    totals = individual.groupby("year").standardized_within_year_variance.sum()
    if not np.allclose(totals, yearly.mean_squared_distance):
        raise ValueError("Feature variances do not sum to total dispersion")
    
    check = yearly.rename(columns={"mean_squared_distance": "saved_total_dispersion"})


    #Load and validate robustness results
    robustness = read_table(CENTROID_DIR / "robustness_yearly_dispersion.csv",
        ["year", "scenario", "mean_squared_distance"], ["scenario", "year"])
    
    scenarios = list(ROBUSTNESS_LABELS)
    
    validate_grid(robustness[robustness.scenario.isin(scenarios)], "scenario", scenarios)
    
    primary = robustness[robustness.scenario == "primary"].sort_values("year")
    
    if not np.allclose(primary.mean_squared_distance, yearly.mean_squared_distance):
        raise ValueError("Primary robustness results disagree with annual dispersion")

    # Load and validate rewriting results
    changes = load_feature_changes()
    historical = load_centroid_distances()
    
    if set(changes.feature) != set(config.FEATURES):
        raise ValueError("LLM feature changes do not match config")
    
    if set(historical.historical_year) != set(YEARS):
        raise ValueError("LLM reference years do not match config; rerun updated stage 07")
    
    return yearly, fit, individual, dim, check, descriptive, robustness, changes, historical


def save(fig, filename):
    """
    Save one manuscript figure as a PNG file.
    """
    folder = OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        folder / f"{filename}.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.15)
    
    plt.close(fig)


# =============================================================================
# Plotting configuration functions
# =============================================================================

def tinted(hex_colour, amt):
    """
    Mix a colour with white to obtain a lighter shade.
    """
    rgb = np.asarray(mcolors.to_rgb(hex_colour))

    return tuple(np.ones(3) * (1 - amt) + rgb * amt)


def feature_colors(dimension):
    """
    Assign distinct colour shades to features within a dimension.
    """
    base = COLOURS[dimension]
    features = FEATURES[dimension]

    # Define shades according to the number of features
    if len(features) == 3:
        shades = [0.55, 0.79, 0.98]
    else:
        shades = [0.44, 0.57, 0.68, 0.78, 0.89, 0.99]

    return {
        feature: tinted(base, shades[i])
        for i, feature in enumerate(features)}


def set_style():
    """
    Configure shared typography and visual styling.
    """
    installed = {
        font.name
        for font in font_manager.fontManager.ttflist}

    # Select the first available serif font
    preferred_fonts = (
        "Times New Roman",
        "Times",
        "Nimbus Roman",
        "Liberation Serif",
        "DejaVu Serif")

    chosen = next(
        (name for name in preferred_fonts if name in installed),
        "DejaVu Serif")

    # Apply shared plotting parameters
    plt.rcParams.update({
        "font.family": chosen,
        "font.size": 10.5,
        "axes.titlesize": 11.6,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.7,
        "ytick.labelsize": 8.7,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#7B8087",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "savefig.facecolor": "white"})

    return chosen


def years_axis(ax, years):
    """
    Apply consistent axis formatting to temporal plots.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        color=GRID,
        lw=0.7,
        alpha=0.85)

    ax.set_axisbelow(True)

    # Configure temporal axis
    ax.set_xlim(years.min() - 0.25, years.max() + 0.25)
    ax.set_xticks(years[::2])
    ax.set_xlabel("Year")

    # Configure tick appearance
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.tick_params(length=2.5, width=0.6)


def tidy_axis(ax, years, label="Year"):
    """
    Format temporal axes for descriptive feature plots.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#DCE1E6", linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(min(years)-0.25, max(years)+0.25)
    ax.set_xticks([y for y in years if y % 2 == 0] + ([max(years)] if max(years) % 2 else []))
    ax.tick_params(length=2.5, width=0.6)
    ax.set_xlabel(label)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))


def axis_style(ax, years):
    """
    Format annual dispersion axes with ticks for every year.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(years.min() - 0.3, years.max() + 0.3)
    ax.set_xticks(years.astype(int))
    ax.tick_params(length=2.7, width=0.6)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))


def style_axes(ax, axis="y"):
    """
    Format axes for the rewriting comparison.
    """
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#A8B0B5", alpha=0.25, linewidth=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, color="#777777")


def get_feature_variance(individual, dimension, feature):
    """
    Retrieve yearly variance values for a specific feature.
    """
    frame = individual[
        (individual.dimension == dimension)
        & (individual.feature == feature)]

    return frame.sort_values("year")


def get_dimension_variance(dim, dimension):
    """
    Retrieve yearly variance values for a specific dimension.
    """
    frame = dim[dim.dimension == dimension]

    return frame.sort_values("year")


def sample_note(data):
    """
    Report feature-specific valid sample sizes from the descriptive table.
    """
    low, high = data.n_valid.min(), data.n_valid.max()
    if low == high:
        return f"N = {int(low):,} valid abstracts per feature and year."
    return f"Valid N per feature and year: {int(low):,}–{int(high):,}."


def plot_feature_statistic(ax, group, colour, *, show_sd=False):
    """
    Plot the annual mean or standard deviation in original units.
    """
    group = group.sort_values("year")
    ax.plot(group.year, group["sd" if show_sd else "mean"],
            color=colour, linewidth=2.05, marker="o", markersize=3.6,
            linestyle="--" if show_sd else "-",
            markerfacecolor="white", markeredgewidth=1.3)
    tidy_axis(ax, sorted(group.year.unique()))


def add_header_legend(fig, colour):
    """
    Position the mean and SD legend below the figure title.
    """
    handles = [Line2D([0], [0], color=colour, linewidth=2.1,
                      linestyle=style, marker="o", markersize=4,
                      markerfacecolor="white") for style in ("-", "--")]
    fig.legend(handles, ["Mean", "SD"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.954), frameon=False,
               fontsize=9.4, handlelength=2.3, columnspacing=2.1)


def finalize_figure(fig, footnote):
    """
    Reserve independent space for title, legend, plots, and footnote.
    """
    fig.tight_layout(rect=(0.025, 0.058, 0.985, 0.895), h_pad=1.6, w_pad=1.3)
    fig.text(0.5, 0.015, footnote, ha="center", fontsize=8.8,
             color="#515B64")


def add_figure_header(fig, handles, labels, title="Temporal development of stylistic dispersion"):
    """
    Add the title and legend to the dispersion figure.
    """
    fig.suptitle(title, fontweight="bold", fontsize=14.5, y=0.985)
    fig.legend(handles, labels, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.925), frameon=False, fontsize=9.4,
               handlelength=2.6, columnspacing=2.0)


def plot_dispersion_series(ax, df, fit):
    """
    Plot annual dispersion, confidence intervals, and the fitted trend.
    """
    x = df.year.to_numpy(dtype=float)
    y = df.mean_squared_distance.to_numpy(dtype=float)
    lower = df.ci_lower.to_numpy(dtype=float)
    upper = df.ci_upper.to_numpy(dtype=float)
    ax.errorbar(x, y, yerr=np.vstack([y-lower, upper-y]), fmt="none",
                ecolor=COLOUR, elinewidth=1.25, capsize=3, alpha=0.85)
    ax.plot(x, y, color=COLOUR, linewidth=2.2, marker="o", markersize=5,
            markerfacecolor="white", markeredgewidth=1.4, zorder=4)
    ax.plot(x, fit, color=TREND, lw=1.8, ls="--", alpha=0.95, zorder=3)
    axis_style(ax, x)
    ax.set_ylabel("Mean squared Euclidean distance")
    ax.set_xlabel("Submission year")
    return x, y, lower, upper


# =============================================================================
# Functions (One for each report figure)
# =============================================================================

def plot_temporal_dispersion(df, fit):
    """
    Plot annual dispersion, approximate 95% confidence intervals, and the OLS trend.
    """
    fig, ax = plt.subplots(figsize=(10.4, 5.65))
    plot_dispersion_series(ax, df, fit)
    
    legend_handles = [
        Line2D([0], [0], color=COLOUR, lw=2.1, marker="o", markersize=4,
               markerfacecolor="white", markeredgewidth=1.2),
        Line2D([0], [0], color=COLOUR, marker="|", lw=1.2),
        Line2D([0], [0], color=TREND, lw=1.7, linestyle="--"),]
    
    add_figure_header(fig, legend_handles, ["Annual mean", "Approx. 95% CI", "OLS trend"])
    fig.subplots_adjust(left=0.115, right=0.97, top=0.8, bottom=0.19)
    fig.text(0.5, 0.07, "Error bars: approximate 95% CIs for annual mean squared centroid distances.",
             ha="center", fontsize=8.5, color=MUTED)
    
    save(fig, "figure_1_temporal_dispersion")


def plot_dimension_variance(individual, dim):
    """
    Plot annual feature variances and dimension means.
    """
    
    fig, grid = plt.subplots(2, 2, figsize=(12.2, 8.45), sharey=True)
    fig.subplots_adjust(left=0.078, right=0.975, top=0.84,
                        bottom=0.095, hspace=0.36, wspace=0.15)
    fig.suptitle("Within-year stylistic variance by linguistic dimension",
                 y=0.985, fontsize=15, fontweight="bold")
    key_handles = [
        Line2D([0], [0], color=MUTED, lw=2.8, marker="o",
               markerfacecolor="white", markersize=4.8),
        Line2D([0], [0], color=MUTED, lw=1.7, alpha=0.65),]
    fig.legend(key_handles, ["Dimension mean (all features)", "Individual feature variance"],
               loc="upper center", bbox_to_anchor=(0.5, 0.946), ncol=2,
               fontsize=9.4, frameon=False, handlelength=2.6)
    
    years = np.sort(individual.year.unique()).astype(float)
    
    for ax, d in zip(grid.flat, COLOURS):
        base = COLOURS[d]
        # Assign feature-specific colour shades
        feature_palette = feature_colors(d)
        handles = []
        labels = []
        for i, f in enumerate(FEATURES[d]):
            frame = get_feature_variance(individual, d, f)
            col = feature_palette[f]
            ax.plot(frame.year, frame.standardized_within_year_variance,
                    lw=1.25, color=col, alpha=0.83,
                    linestyle=STYLES[i], zorder=2)
            handles.append(Line2D([0], [0], color=col, lw=1.45,
                                  linestyle=STYLES[i]))
            labels.append(LABELS[f])
        main = get_dimension_variance(dim, d)
        ax.plot(main.year, main.dimension_mean_variance,
                color=base, lw=3, marker="o", markersize=4.5,
                markerfacecolor="white", markeredgewidth=1.4, zorder=5)
        years_axis(ax, years)
        ax.set_ylabel("Standardized feature variance")
        # Position feature legends inside each panel
        ax.set_ylim(min(0.58, individual.standardized_within_year_variance.min() * 0.95),
                    max(1.57, individual.standardized_within_year_variance.max() * 1.15))
        ax.set_title(d.title(), loc="left", fontweight="bold", pad=7)
        ax.legend(handles, labels, loc="upper left",
                  bbox_to_anchor=(0.008, 0.987),
                  ncol=3, columnspacing=0.9, handlelength=1.55,
                  fontsize=7.5 if d == "grammatical" else 8.0,
                  frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.93, borderaxespad=0, borderpad=0.25,
                  labelspacing=0.5)
    
    fig.text(0.5, 0.025,
             "Dark curves show dimension means; lighter curves show individual standardized feature variances.",
             ha="center", color=MUTED, fontsize=8.6)
    
    save(fig, "figure_2_dimension_variance")


def plot_llm_rewriting(feature_changes, centroid_distances):
    """
    Plot standardized feature changes and distances to historical centroids.
    """
    
    fig = plt.figure(figsize=(16.2, 8.15))
    
    # Reserve separate axes for panel titles and legends
    grid = fig.add_gridspec(
        2, 2,
        height_ratios=[0.16, 0.84],
        width_ratios=[1.20, 1.0],
        left=0.173, right=0.975, top=0.88, bottom=0.105,
        wspace=0.27, hspace=0.02)
    
    header_a = fig.add_subplot(grid[0, 0])
    header_b = fig.add_subplot(grid[0, 1])
    ax_a = fig.add_subplot(grid[1, 0])
    ax_b = fig.add_subplot(grid[1, 1])

    fig.suptitle(
        "Stylistic effects of LLM rewriting",
        fontsize=16, fontweight="bold", y=0.963)

    for header in (header_a, header_b):
        header.set_axis_off()
        header.set_xlim(0, 1)
        header.set_ylim(0, 1)

    header_a.text(0.5, 0.86, "A. Standardized feature changes",
                  ha="center", va="center", fontsize=12.4, fontweight="bold")
    header_b.text(0.5, 0.86, "B. Distance to historical centroids",
                  ha="center", va="center", fontsize=12.4, fontweight="bold")

    dimension_handles = [
        Patch(facecolor=COLOURS[d], edgecolor="none", label=d.capitalize())
        for d in ("lexical", "structural", "grammatical", "punctuation")]
    
    header_a.legend(
        handles=dimension_handles,
        loc="center", bbox_to_anchor=(0.5, 0.35),
        ncol=4, frameon=False, fontsize=9.1,
        columnspacing=1.12, handlelength=1.25, handletextpad=0.38,
        borderaxespad=0)

    version_handles = [
        plt.Line2D([0], [0], color=ORIGINAL_COLOR, marker="o", lw=2.2,
                   markersize=4.8, label=f"Original ({config.REWRITE_YEAR} sample)"),
        plt.Line2D([0], [0], color=REWRITTEN_COLOR, marker="o", lw=2.2,
                   markersize=4.8, label="LLM-rewritten sample"),]
    
    header_b.legend(
        handles=version_handles, loc="center", bbox_to_anchor=(0.5, 0.35),
        ncol=2, frameon=False, fontsize=9.1,
        columnspacing=1.4, handlelength=2.1, handletextpad=0.55,
        borderaxespad=0)

    # Panel A: standardized feature changes
    changes = feature_changes.sort_values("standardized_difference")
    ax_a.barh(
        changes["feature_label"], changes["standardized_difference"],
        color=changes["color"], edgecolor="none", alpha=0.95, height=0.76)
    ax_a.axvline(0, color="#333333", lw=1.0, zorder=2)
    ax_a.set_xlabel("Mean difference / historical standard deviation", labelpad=9)
    ax_a.set_ylabel("Linguistic feature", labelpad=9)
    style_axes(ax_a, axis="x")
    ax_a.margins(x=0.075, y=0.035)

    # Panel B: distances to historical reference centroids
    for version, color in (("original", ORIGINAL_COLOR), ("rewritten", REWRITTEN_COLOR)):
        subset = centroid_distances.loc[centroid_distances["version"] == version]
        ax_b.plot(
            subset["historical_year"], subset["squared_centroid_distance"],
            marker="o", markersize=4.8, linewidth=2.4,
            markerfacecolor="white", markeredgewidth=1.5,
            color=color, zorder=3)
        closest = subset.loc[subset["squared_centroid_distance"].idxmin()]
        ax_b.scatter(
            [closest["historical_year"]], [closest["squared_centroid_distance"]],
            color=color, edgecolor="white", linewidth=0.75,
            s=65, zorder=5)

    years = sorted(centroid_distances["historical_year"].astype(int).unique())
    ax_b.set_xticks(years)
    ax_b.set_xlabel("Historical reference year", labelpad=9)
    ax_b.set_ylabel("Squared Euclidean centroid distance", labelpad=9)
    ax_b.margins(x=0.035, y=0.11)
    style_axes(ax_b, axis="y")
    save(fig, "figure_3_llm_rewriting")


def plot_robustness(data):
    """
    Compare annual dispersion indexed to the first year of each specification.
    """
    
    fig, ax = plt.subplots(figsize=(10.4, 5.65))
    colors = [INK, *COLOURS.values()]
    for (scenario, label), color, style in zip(ROBUSTNESS_LABELS.items(), colors, STYLES):
        group = data[data.scenario == scenario].sort_values("year")
        values = group.mean_squared_distance
        if values.iloc[0] <= 0:
            raise ValueError(f"Invalid baseline dispersion: {scenario}")
        ax.plot(group.year, 100 * values / values.iloc[0], color=color,
                linestyle=style, marker="o", markersize=4,
                markerfacecolor="white", linewidth=2, label=label)
    axis_style(ax, np.asarray(YEARS))
    ax.set_xlabel("Submission year")
    ax.set_ylabel(f"Indexed stylistic dispersion ({YEARS[0]} = 100)")
    fig.suptitle("Temporal stylistic dispersion under alternative analytical specifications",
                 fontsize=14, fontweight="bold", y=0.98)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.92),
               ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.76, bottom=0.19)
    fig.text(0.5, 0.06, "Each specification is indexed to its own baseline. "
             "Final-year exclusion is reported separately.", ha="center", fontsize=8.5)
    
    save(fig, "figure_D1_robustness")


def plot_feature_descriptives(data, dimension, colour, features, filename, suffix=None):
    """
    Plot annual feature means and standard deviations in original units.
    """
    subset = data[data.dimension == dimension]

    fig, grid = plt.subplots(len(features), 2,
                             figsize=(11, 2.75 * len(features) + 1.5),
                             squeeze=False)
    for row, feature in enumerate(features):
        v = subset[subset.feature == feature]
        for col, metric in enumerate(("mean", "sd")):
            ax = grid[row, col]
            plot_feature_statistic(ax, v, colour, show_sd=(metric == "sd"))
            ax.set_title(f"{DESCRIPTIVE_LABELS.get(feature, LABELS[feature])} — {metric.upper() if metric == "sd" else "Mean"}",
                         loc="left", pad=8, fontweight="bold", fontsize=10.5)
            ax.set_ylabel(UNITS.get(feature, "Proportion"))

    part = f" · Part {suffix}" if suffix else ""
    fig.suptitle(f"{dimension.title()} feature means and standard deviations{part}",
                 fontsize=14.5, fontweight="bold", y=0.995)
    add_header_legend(fig, colour)
    finalize_figure(fig,
                    "Mean (left) and SD (right) in original feature units. "
                    f"Independent y-axes; {sample_note(subset[subset.feature.isin(features)])}")
    save(fig, filename)


def plot_dimension_contributions(dim, check):
    """
    Plot additive dimension contributions to annual dispersion.
    """
    years = np.sort(dim.year.unique()).astype(float)
    pivot = dim.pivot(index="year", columns="dimension", values="dimension_sum_variance").loc[years]
    names = list(COLOURS)
    curves = [pivot[d].to_numpy(dtype=float) for d in names]
    total = np.sum(curves, axis=0)
    saved = check.set_index("year").loc[years, "saved_total_dispersion"].to_numpy()
    if not np.allclose(total, saved, atol=2e-6, rtol=2e-6):
        raise ValueError("Summed dimension contributions do not match centroid totals")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.7, 8.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.115, right=0.965, top=0.79, bottom=0.11, hspace=0.33)
    fig.suptitle("Additive contributions to annual stylistic dispersion",
                 y=0.977, fontsize=15, fontweight="bold")
    c = [COLOURS[d] for d in names]
    ax1.stackplot(years, *curves, colors=c, alpha=0.37, linewidth=0.5,
                         edgecolor="white", labels=[d.title() for d in names])
    ax1.plot(years, total, color=INK, lw=2.6, marker="o", markersize=4.0, zorder=5)
    ax1.set_ylabel('Total dispersion\n(sum of feature variances)')
    ax1.set_title("A. Total dispersion and its four additive components",
                  fontsize=10.5, loc="left", fontweight="bold", pad=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color=GRID, alpha=0.7)
    ax1.set_axisbelow(True)
    for d, series in zip(names, curves):
        ax2.plot(years, series, color=COLOURS[d], lw=2.4,
                 marker="o", markersize=3.5)
    years_axis(ax2, years)
    ax2.set_xticks(years.astype(int))
    ax2.set_ylabel('Dimension sum of\nstandardized feature variances')
    ax2.set_title("B. Absolute contribution from each dimension",
                  fontsize=10.5, loc="left", fontweight="bold", pad=9)
    handles = [Line2D([0], [0], color=INK, lw=2.6)] + [
        Line2D([0], [0], color=COLOURS[d], lw=2.5) for d in names]
    
    fig.legend(handles, ["Total"] + [d.title() for d in names],
               loc="upper center", bbox_to_anchor=(0.5, 0.921), ncol=5,
               fontsize=9.3, frameon=False, handlelength=2.0)
    fig.text(0.5, 0.034,
             "Each dimension is the SUM of its feature variances; grammatical includes six features, other dimensions three.",
             ha="center", color=MUTED, fontsize=8.7)
    
    save(fig, "figure_G1_dimension_contributions")


def plot_feature_contributions(individual):
    """
    Plot feature-specific contributions to the change in dispersion.
    """
    years = sorted(individual.year.unique())
    if len(years) < 2:
        raise ValueError("At least two years are required")
    start, end = years[0], years[-1]
    first = individual[individual.year == start].set_index("feature")
    last = individual[individual.year == end].set_index("feature")
    changes = (last.standardized_within_year_variance -
               first.standardized_within_year_variance).sort_values()
    dims = first.loc[changes.index, "dimension"]
    colors = [COLOURS[d] for d in dims]
    fig, ax = plt.subplots(figsize=(9.4, 6.8))
    fig.subplots_adjust(left=0.235, right=0.96, top=0.81, bottom=0.13)
    fig.suptitle("Feature contributions to the change in stylistic dispersion",
                 y=0.978, fontsize=14.5, fontweight="bold")
    ax.barh([LABELS[f] for f in changes.index], changes.values, color=colors, alpha=0.82)
    ax.axvline(0, color=INK, lw=0.9)
    ax.grid(axis="x", color=GRID, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()
    ax.set_xlabel(f'Change in standardized within-year variance ({start} to {end})')
    fig.legend([Line2D([0], [0], color=c, lw=5) for c in COLOURS.values()],
               [d.title() for d in COLOURS], loc="upper center",
               bbox_to_anchor=(0.5, 0.912), ncol=4, frameon=False, fontsize=9.2)
    fig.text(0.5, 0.04,
             "Negative values contributed to decreasing total dispersion; positive values contributed to increasing dispersion.",
             ha="center", color=MUTED, fontsize=8.5)
    
    save(fig, "figure_G2_feature_contributions")


# =============================================================================
# Main
# =============================================================================

def main():
    """
    Generate only the figures selected for the final manuscript.
    """
    set_style()
    
    yearly, fit, individual, dim, check, descriptive, robustness, changes, historical = load_results()
    
    # Generate main report figures
    plot_temporal_dispersion(yearly, fit)
    plot_dimension_variance(individual, dim)
    plot_llm_rewriting(changes, historical)

    # Generate Appendix D
    plot_robustness(robustness)

    # Generate the five descriptive figures in manuscript order
    for dimension, number in (("lexical", 1), ("structural", 2),
                              ("grammatical", 3), ("punctuation", 5)):
        
        members = sorted(FEATURES[dimension])
        
        if dimension == "lexical":
            members = ["content_word_ratio", "mattr", "mean_word_length"]
        
        if dimension == "grammatical":
            for part in (1, 2):
                plot_feature_descriptives(descriptive, dimension, COLOURS[dimension],
                    members[(part - 1) * 3:part * 3],
                    f"figure_F{number + part - 1}_grammatical_part_{part}", suffix=part)
        else:
            plot_feature_descriptives(descriptive, dimension, COLOURS[dimension],
                members, f"figure_F{number}_{dimension}")

    # Generate Appendix G
    plot_dimension_contributions(dim, check)
    plot_feature_contributions(individual)
    print(f"Saved 11 figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
