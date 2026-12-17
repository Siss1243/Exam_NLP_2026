"""
Description
-----------
Prepare a balanced corpus of arXiv research abstracts for stylistic analysis.

Filter by original submission year, normalize technical notation while
preserving original texts, and retain abstracts between the 5th and 95th
percentiles of normalized prose-word counts. Sample an equal number of
abstracts per year and save the prepared dataset
alongside descriptive statistics for methodological documentation.

Mathematical expressions are replaced with MATEXPRESS to provide a
consistent input format for the StyleProfiler.


Examples
--------
Prepare the default quant-ph dataset:
    python -m src.02_prepare_data

Prepare another arXiv category:
    python -m src.02_prepare_data --input data/raw/math_co/abstracts.csv

Regenerate an existing prepared dataset:
    python -m src.02_prepare_data --input data/raw/math_co/abstracts.csv --overwrite

"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import argparse
import math
import json
from pathlib import Path
import pandas as pd
import html
import re
import unicodedata

# Local imports
import config



# =============================================================================
# PATHS
# =============================================================================

# Default input dataset (quantum physics)
INPUT_PATH = (
    config.DATA_DIR
    / "raw"
    / config.CATEGORY_DIRS[config.ARXIV_CATEGORY]
    / "abstracts.csv")

# =============================================================================
# Functions
# =============================================================================

def load_data(input_path = INPUT_PATH):
    """
    Load a CSV dataset containing research abstracts.
    """

    # Convert input path to Path
    input_path = Path(input_path)

    # Check that the dataset exists
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}")

    print(f"Loading dataset: {input_path}")

    # Load the raw data
    data = pd.read_csv(input_path, dtype=str, keep_default_na=False)

    print(f"Loaded {len(data):,} records.")

    return data


def filter_years(data, start_year=config.START_YEAR, end_year=config.END_YEAR):
    """
    Filter abstracts by their original arXiv submission year.
    """

    # Extract the first submission year from the version history
    def extract_year(versions):
        try:
            created = json.loads(versions)[0]["created"]
            return int(created.split()[3])
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
            return None

    # Add submission year without changing the original abstracts
    data = data.copy()
    data["year"] = data["versions"].apply(extract_year)

    # Keep only abstracts within the selected period
    data = data[data["year"].between(start_year, end_year)].copy()

    return data


def normalize_text(data):
    """
    Normalize technical notation.

    Preserve original abstracts and create an analysis_text column.
    Mathematical expressions are replaced with MATEXPRESS.
    Bibliographic LaTeX commands are removed, while textual
    content inside formatting commands is preserved.
    """

    # Normalize one abstract at a time
    def normalize_abstract(text):

        # Decode HTML entities
        text = html.unescape(str(text))

        # Remove HTML tags
        text = re.sub(
            r"</?[A-Za-z][^>]*>",
            " ",
            text,)

        # Replace LaTeX mathematical environments
        text = re.sub(
            r"\\begin\{(equation\*?|align\*?|gather\*?|"
            r"multline\*?|displaymath|math)\}"
            r".*?\\end\{\1\}",
            " MATEXPRESS ",
            text,
            flags=re.DOTALL,)

        # Replace delimited LaTeX mathematics
        math_pattern = (
            r"(?<!\\)\$\$.*?(?<!\\)\$\$"
            r"|\\\[.*?\\\]"
            r"|\\\(.*?\\\)"
            r"|(?<!\\)\$(?:\\.|[^$\\])*(?<!\\)\$")

        text = re.sub(
            math_pattern,
            " MATEXPRESS ",
            text,
            flags=re.DOTALL,)

        # Remove bibliographic citations and cross-references
        reference_pattern = (
            r"\\(?:cite[a-zA-Z]*|ref|eqref|autoref|pageref)"
            r"\*?(?:\[[^\[\]]*\]){0,2}\{[^{}]*\}")

        text = re.sub(
            reference_pattern,
            " ",
            text,)

        # Preserve words inside LaTeX formatting commands
        formatting_pattern = (
            r"\\(?:textbf|textit|emph|texttt|textrm|"
            r"textsc|textsf|textnormal|underline)"
            r"\{([^{}]*)\}")

        # Repeat to handle simple nested formatting
        for _ in range(3):
            updated = re.sub(
                formatting_pattern,
                r"\1",
                text,)
            if updated == text:
                break
            text = updated

        # Preserve words inside older LaTeX formatting syntax
        text = re.sub(
            r"\{\\(?:it|bf|rm|em|tt|sc)\s+([^{}]*)\}",
            r"\1",
            text,)

        # Convert common LaTeX accents to Unicode
        accent_marks = {
            '"': "\u0308",
            "'": "\u0301",
            "`": "\u0300",
            "^": "\u0302",
            "~": "\u0303",
            "=": "\u0304",
            ".": "\u0307",
            "c": "\u0327",
            "v": "\u030C",
            "u": "\u0306",}

        accent_pattern = re.compile(
            r"\\([\"'`^~=\.cvu])"
            r"(?:\{([A-Za-z])\}|([A-Za-z]))")

        def convert_accent(match):
            accent = accent_marks[match.group(1)]
            letter = match.group(2) or match.group(3)
            return unicodedata.normalize(
                "NFC",
                letter + accent,)

        text = accent_pattern.sub(
            convert_accent,
            text,)

        # Convert common escaped LaTeX characters
        escaped_characters = {
            r"\%": "%",
            r"\&": "&",
            r"\_": "_",
            r"\#": "#",
            r"\{": "{",
            r"\}": "}",}

        for latex_form, character in escaped_characters.items():
            text = text.replace(latex_form, character)

        # Remove URLs
        text = re.sub(
            r"https?://[^\s]+|www\.[^\s]+",
            " ",
            text,
            flags=re.IGNORECASE,)

        # Standardize dash variants
        text = text.replace("–", "-").replace("—", "-").replace("−", "-")

        # Standardize quotation marks and apostrophes
        text = text.replace("“", '"').replace("”", '"')
        text = text.replace("‘", "'").replace("’", "'")

        # Normalize whitespace without changing case
        text = re.sub(r"\s+", " ", text).strip()

        return text

    # Create the analysis representation
    data = data.copy()
    data["analysis_text"] = data["abstract"].apply(
        normalize_abstract)

    return data


def count_words(data):
    """
    Calculate raw and normalized prose-word counts.
    %MATEXPRESS
    """

    data = data.copy()

    # Count whitespace-separated words in original abstracts
    data["raw_word_count"] = data["abstract"].str.split().str.len()

    # Exclude mathematical placeholders from prose-word counts
    prose_text = data["analysis_text"].str.replace(
        r"\bMATEXPRESS\b", " ", regex=True)

    data["prose_word_count"] = prose_text.str.count(
        r"[A-Za-z]+(?:['’-][A-Za-z]+)*")

    return data


def filter_lengths(data):
    """
    retain the central 90% of normalized prose-word counts.
    """

    # Calculate pooled prose-word percentiles
    lower_percentile = float(data["prose_word_count"].quantile(0.05))
    upper_percentile = float(data["prose_word_count"].quantile(0.95))

    # Convert percentile thresholds to integer word counts
    min_words = math.ceil(lower_percentile)
    max_words = math.floor(upper_percentile)

    # Retain abstracts within the pooled length interval
    filtered_data = data[
        data["prose_word_count"].between(min_words, max_words)].copy()

    print(
        f"Prose-word percentiles: P5={lower_percentile:.2f}, "
        f"P95={upper_percentile:.2f}")
    print(f"Applied prose-word limits: {min_words}–{max_words}")

    return data, filtered_data


def sample_data(data, random_seed=config.RANDOM_SEED):
    """
    Balance the dataset by sampling the same number of abstracts per year (smallest year determines the sample size)
    """
    # Count available abstracts for each year
    year_counts = data["year"].value_counts().sort_index()

    #Determine the smallest available year count
    sample_per_year = year_counts.min()

    # Randomly sample the same number of abstracts for each year
    sampled_data = (
        data.groupby("year", group_keys=False)
        .sample(n=sample_per_year, random_state=random_seed)
        .sort_values(["year", "id"])
        .reset_index(drop=True))

    return sampled_data



def summarize_data(raw_data, year_data, normalized_data, length_data, sampled_data):
    """
    Summarize original data, normalization, percentile filtering, and sampling.
    """

    def length_stats(lengths):
        if lengths.empty:
            return None
        return {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": round(float(lengths.mean()), 2),
            "median": round(float(lengths.median()), 2),
            "sd": round(float(lengths.std()), 2),
            "p5": round(float(lengths.quantile(0.05)), 2),
            "p95": round(float(lengths.quantile(0.95)), 2),}

    raw_lengths = raw_data["abstract"].str.split().str.len()
    year_lengths = year_data["abstract"].str.split().str.len()
    prose_lengths = normalized_data["prose_word_count"]

    # The same pooled thresholds used by filter_lengths()
    prose_p5 = float(prose_lengths.quantile(0.05))
    prose_p95 = float(prose_lengths.quantile(0.95))
    min_words = math.ceil(prose_p5)
    max_words = math.floor(prose_p95)

    n_raw = len(raw_data)
    n_years = len(year_data)
    n_lengths = len(length_data)
    n_final = len(sampled_data)

    available_per_year = length_data["year"].value_counts().sort_index()
    limiting_year = int(available_per_year.idxmin())
    sample_per_year = int(available_per_year.min())

    summary = {
        "original_records": n_raw,
        "start_year": config.START_YEAR,
        "end_year": config.END_YEAR,
        "after_year_filter": n_years,
        "after_length_filter": n_lengths,
        "after_sampling": n_final,
        "prose_p5": round(prose_p5, 2),
        "prose_p95": round(prose_p95, 2),
        "min_prose_words": min_words,
        "max_prose_words": max_words,
        "removed_by_year": n_raw - n_years,
        "removed_by_length": n_years - n_lengths,
        "removed_by_sampling": n_lengths - n_final,
        "year_retention_pct": round(100 * n_years / n_raw, 2),
        "length_retention_pct": round(100 * n_lengths / n_years, 2),
        "total_retention_pct": round(100 * n_final / n_raw, 2),
        "temporal_corpus_retention_pct": round(100 * n_final / n_years, 2),
        "limiting_year": limiting_year,
        "sample_per_year": sample_per_year,
        "random_seed": config.RANDOM_SEED,
        "original_raw_length_stats": length_stats(raw_lengths),
        "year_filtered_raw_length_stats": length_stats(year_lengths),
        "pre_filter_prose_length_stats": length_stats(prose_lengths),
        "length_filtered_prose_stats": length_stats(
            length_data["prose_word_count"]),
        "final_prose_length_stats": length_stats(
            sampled_data["prose_word_count"]),}

    yearly_summary = pd.DataFrame({
        "before_length_filter": normalized_data.groupby("year").size(),
        "after_length_filter": length_data.groupby("year").size(),
        "after_sampling": sampled_data.groupby("year").size(),}).fillna(0).astype(int)

    yearly_summary["length_retention_pct"] = (
        100 * yearly_summary["after_length_filter"]
        / yearly_summary["before_length_filter"]).round(2)

    yearly_lengths = (
        sampled_data.groupby("year")["prose_word_count"]
        .agg(mean_prose_words="mean",
            sd_prose_words="std",
            median_prose_words="median",
            min_prose_words="min",
            max_prose_words="max",).round(2))

    yearly_summary = yearly_summary.join(yearly_lengths).reset_index()
    return summary, yearly_summary


def save_data(
    sampled_data,
    summary,
    yearly_summary,
    input_path=INPUT_PATH,
    overwrite=False,):
    """
    Save the prepared corpus and preparation statistics.
    """

    # Determine the dataset name from the raw input directory
    dataset_name = Path(input_path).parent.name

    # Define output directories
    prepared_dir = config.DATA_DIR / "prepared" / dataset_name
    descriptives_dir = config.OUTPUT_DIR / "descriptives" / dataset_name

    # Define output paths
    prepared_path = prepared_dir / "abstracts.csv"
    summary_path = descriptives_dir / "preparation_summary.json"
    yearly_path = descriptives_dir / "yearly_statistics.csv"

    # Protect existing prepared datasets
    if prepared_path.exists() and not overwrite:
        raise FileExistsError(
            f"Prepared dataset already exists: {prepared_path}. "
            "Enable overwrite to replace it.")

    # Create output directories
    prepared_dir.mkdir(parents=True, exist_ok=True)
    descriptives_dir.mkdir(parents=True, exist_ok=True)

    # Save the prepared corpus
    sampled_data.to_csv(
        prepared_path,
        index=False)

    # Save overall preparation statistics
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False)

    # Save yearly statistics
    yearly_summary.to_csv(
        yearly_path,
        index=False)

    print(f"\nPrepared dataset saved to: {prepared_path}")
    print(f"Descriptive statistics saved to: {descriptives_dir}")

    return prepared_path


# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """Set up command-line arguments for data preparation."""

    parser = argparse.ArgumentParser(
        description="Prepare and inspect research abstracts.")

    # Select the raw input dataset
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Path to raw input CSV (default: configured category).")

    # Allow replace of an existing prepared dataset
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing prepared dataset.")

    return parser


# =============================================================================
# Main
# =============================================================================

def main(input_path=INPUT_PATH, overwrite=False):
    """
    Prepare the percentile-filtered, annually balanced abstract corpus.
    """

    raw_data = load_data(input_path)
    year_data = filter_years(raw_data)
    normalized_data = normalize_text(year_data)
    normalized_data = count_words(normalized_data)

    #Apply pooled length filtering
    normalized_data, length_data = filter_lengths(normalized_data)
    
    #Create anual balance
    sampled_data = sample_data(length_data)

    # Summarise and save
    summary, yearly_summary = summarize_data(
        raw_data,
        year_data,
        normalized_data,
        length_data,
        sampled_data)

    save_data(
        sampled_data,
        summary,
        yearly_summary,
        input_path=input_path,
        overwrite=overwrite)


    #Prints, remove later

    print("\n" + "=" * 60)
    print("CORPUS PREPARATION SUMMARY")
    print("=" * 60)
    print(f"Input dataset:        {input_path}")
    print(f"Years:                {config.START_YEAR}–{config.END_YEAR}")
    print(
        f"P5–P95 prose range:   {summary['prose_p5']}–"
        f"{summary['prose_p95']} words"
    )
    print(
        f"Applied length limits: {summary['min_prose_words']}–"
        f"{summary['max_prose_words']} prose words"
    )
    print(f"Original records:     {summary['original_records']:,}")
    print(f"After year filter:    {summary['after_year_filter']:,}")
    print(f"After length filter:  {summary['after_length_filter']:,}")
    print(f"After sampling:       {summary['after_sampling']:,}")
    print(f"Removed by year:      {summary['removed_by_year']:,}")
    print(f"Removed by length:    {summary['removed_by_length']:,}")
    print(f"Removed by sampling:  {summary['removed_by_sampling']:,}")
    print(f"Limiting year:        {summary['limiting_year']}")
    print(f"Sample per year:      {summary['sample_per_year']:,}")
    print(
        "Final / year-filtered: "
        f"{summary['temporal_corpus_retention_pct']:.2f}%"
    )
    print(f"Final / original:     {summary['total_retention_pct']:.2f}%")
    print("=" * 60)
    
    return sampled_data

# Run from command line
if __name__ == "__main__":
    args = setup_parser().parse_args()

    main(
        input_path=args.input,
        overwrite=args.overwrite)
