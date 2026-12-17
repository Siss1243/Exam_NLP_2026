"""
Description
-----------
Extract 15 linguistic features from prepared arXiv abstracts.

Applies the LinguisticProfiler to the analysis_text column and
appends the resulting features to the prepared dataset.

Examples
--------
Extract features from the fixed exam dataset:
    python -m src.03_extract_features

Extract features from another prepared dataset:
    python -m src.03_extract_features --input data/prepared/math_co/abstracts.csv --output output/features/math_co/abstracts_features.csv

Run through master:
    python master.py --features
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import argparse
from pathlib import Path
import pandas as pd

# Local imports
import config
from style_profiler.profiler import LinguisticProfiler


# =============================================================================
# PATHS
# =============================================================================

# Default prepared corpus for the exam analysis
INPUT_PATH = config.SAMPLE_PATH

# Default feature output for the exam analysis
OUTPUT_PATH = (
    config.OUTPUT_DIR
    / "features"
    / config.CATEGORY_DIRS[config.ARXIV_CATEGORY]
    / "abstracts_features.csv")

# =============================================================================
# Functions
# =============================================================================

def extract_features(data):
    """
    Append 15 linguistic features to a prepared DataFrame.

    Preserves the original columns and row order.
    """

    # Validate the required text column
    if "analysis_text" not in data.columns:
        raise ValueError(
            "Input data must contain an analysis_text column.")

    # Initialize the profiler using config
    profiler = LinguisticProfiler(
        model=config.SPACY_MODEL,
        batch_size=config.BATCH_SIZE,
        mattr_window=config.MATTR_WINDOW,
        pos_ngram_size=config.POS_NGRAM_SIZE,
        excluded_tokens=config.EXCLUDED_TOKENS)

    # Extract linguistic features from normalized texts
    features = profiler.transform(
        data["analysis_text"],
        show_progress=True)

    # Verify that the expected features were extracted
    if tuple(features.columns) != config.FEATURES:
        raise ValueError(
            "Extracted features do not match config.FEATURES.")

    # Prevent duplicate feature columns
    overlapping = set(features.columns) & set(data.columns)

    if overlapping:
        raise ValueError(
            f"Feature columns already exist: {sorted(overlapping)}")

    # Align both dataframes
    result = pd.concat(
        [data.reset_index(drop=True),
        features.reset_index(drop=True),],axis=1)

    return result

# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """Set up command-line arguments for feature extraction."""

    parser = argparse.ArgumentParser(
        description="Extract linguistic features from arXiv abstracts.")

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Path to the prepared abstracts CSV.",)

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Path to the feature output CSV.",)

    return parser


# =============================================================================
# Main
# =============================================================================

def main(data=None, input_path=INPUT_PATH, output_path=OUTPUT_PATH):
    """
    Extract and save linguistic features.

    Accept a prepared DF or load one from disk.
    Return the combined DF.
    """

    # Load prepared data when running independently
    if data is None:
        input_path = Path(input_path)

        if not input_path.is_file():
            raise FileNotFoundError(
                f"Prepared dataset not found: {input_path}")

        print(f"Loading prepared data: {input_path}")

        data = pd.read_csv(input_path, dtype={"id": str},)

    # Extract linguistic features
    print(f"Processing {len(data):,} abstracts...")

    result = extract_features(data)

    # Create the output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True,)

    # Save the combined dataset
    result.to_csv(output_path, index=False,)

    print(f"Features extracted: {result.shape[1] - data.shape[1]}")
    print(f"Final dataset shape: {result.shape}")
    print(f"Saved to: {output_path}")

    return result


# Run from command line
if __name__ == "__main__":

    args = setup_parser().parse_args()

    main(
        input_path=args.input,
        output_path=args.output,)