
"""
Description
-----------
Orchestrate the complete NLP analysis pipeline for arXiv abstracts.

Run data preparation, linguistic feature extraction, descriptive analysis,
centroid analysis, statistical testing, and LLM rewriting analysis.

Generate report figures from the saved results of the fixed exam analysis.

Examples
--------
Run the complete exam analysis (stages 03–07):
    python master.py --all

Run the analysis on another prepared arXiv category (stages 03–06):
    python master.py --all --category math.CO

Run a separate custom quant-ph analysis:
    python master.py --all --custom

Download raw data for another category:
    python master.py --download --category math.CO

Prepare and sample downloaded raw data:
    python master.py --prepare --category math.CO

Regenerate an existing prepared dataset:
    python master.py --prepare --category math.CO --overwrite

Generate figures for the fixed exam analysis:
    python master.py --figures

Run individual analysis stages:
    python master.py --features
    python master.py --analyze
    python master.py --centroid
    python master.py --statistics
    python master.py --rewriting
"""

# =============================================================================
# Imports
# =============================================================================

# Standard library imports
import argparse
import importlib

# Local imports
import config


# =============================================================================
# Helper Functions
# =============================================================================

def load_module(module_name):
    """
    Import a numbered pipeline module when needed.
    """

    return importlib.import_module(
        f"src.{module_name}")


def get_pipeline_paths(category, custom=False):
    """
    Return input and output paths for exam or custom analyses.
    """

    if category not in config.CATEGORY_DIRS:
        raise ValueError(f"Unknown category: {category}")

    category_dir = config.CATEGORY_DIRS[category]

    # Allow new quant-ph analyses
    run_name = (
        "quant_custom"
        if custom and category == config.ARXIV_CATEGORY
        else category_dir)

    # Dataset paths
    raw_path = (
        config.DATA_DIR
        / "raw"
        / category_dir
        / "abstracts.csv")

    prepared_path = (
        config.DATA_DIR
        / "prepared"
        / category_dir
        / "abstracts.csv"
        if custom or category != config.ARXIV_CATEGORY
        else config.SAMPLE_PATH)

    # Feature extraction output
    feature_path = (
        config.OUTPUT_DIR
        / "features"
        / run_name
        / "abstracts_features.csv")

    # Analysis output directories
    analysis_dir = config.OUTPUT_DIR / "analysis" / run_name
    centroid_dir = config.OUTPUT_DIR / "centroid" / run_name
    statistics_dir = config.OUTPUT_DIR / "statistics" / run_name

    # LLM rewriting is restricted to the fixed exam analysis
    llm_output_dir = (
        config.OUTPUT_DIR
        / "rewriting"
        / config.CATEGORY_DIRS[config.ARXIV_CATEGORY])

    return {
        "raw": raw_path,
        "prepared": prepared_path,
        "features": feature_path,
        "analysis": analysis_dir,
        "centroid": centroid_dir,
        "statistics": statistics_dir,
        "llm_input": config.REWRITTEN_PATH,
        "llm_output": llm_output_dir,}


def check_input(path):
    """
    Verify that a required input file exists.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"Required input file not found: {path}")


# =============================================================================
# Pipeline Functions
# =============================================================================

def run_pipeline(stage=None, download=False, category=config.ARXIV_CATEGORY,
                 custom=False, overwrite=False):
    """
    Execute selected pipeline stages in the correct order.

    The default analysis uses fixed exam datasets, to ensure reproducability.
    Downloading og prepare is optional and must be explicitly requested.
    """

    # Validate category
    if category not in config.CATEGORY_DIRS:
        raise ValueError(
            f"Unknown category: {category}")

    # Define pipeline paths
    custom_run = custom or category != config.ARXIV_CATEGORY
    paths = get_pipeline_paths(category, custom=custom_run)


    run_all = stage == "all"


    # -------------------------------------------------------------------------
    # Stage 1: Load data
    # -------------------------------------------------------------------------

    if download:

        print("\n[01/07] Loading arXiv data")

        load_module("01_load_data").main(
            category=category,
            download=True,
            overwrite=overwrite)

    # -------------------------------------------------------------------------
    # Stage 2: Prepare data
    # -------------------------------------------------------------------------

    if stage == "prepare":

        print("\n[02/07] Preparing data")

        check_input(paths["raw"])

        load_module("02_prepare_data").main(
            input_path=paths["raw"],
            overwrite=overwrite)

    # -------------------------------------------------------------------------
    # Stage 3: Extract features
    # -------------------------------------------------------------------------

    if run_all or stage == "features":

        print("\n[03/07] Extracting linguistic features")

        check_input(paths["prepared"])

        load_module("03_extract_features").main(
            input_path=paths["prepared"],
            output_path=paths["features"])

    # -------------------------------------------------------------------------
    # Stage 4: Feature analysis
    # -------------------------------------------------------------------------

    if run_all or stage == "analysis":

        print("\n[04/07] Analyzing linguistic features")

        check_input(paths["features"])

        load_module("04_feature_analysis").main(
            category=category,
            input_path=paths["features"],
            output_dir=paths["analysis"],)

    # -------------------------------------------------------------------------
    # Stage 5: Centroid analysis
    # -------------------------------------------------------------------------

    if run_all or stage == "centroid":

        print("\n[05/07] Running centroid analysis")

        check_input(paths["features"])

        load_module("05_centroid_analysis").main(
            category=category,
            input_path=paths["features"],
            output_dir=paths["centroid"],)

    # -------------------------------------------------------------------------
    # Stage 6: Statistical analysis
    # -------------------------------------------------------------------------

    if run_all or stage == "statistics":

        print("\n[06/07] Running statistical analysis...")

        load_module("06_statistical_analysis").main(
            category=category,
            input_dir=paths["centroid"],
            output_dir=paths["statistics"],)

    # -------------------------------------------------------------------------
    # Stage 7: LLM rewriting analysis
    # -------------------------------------------------------------------------

    # LLM rewriting is only available for quant-ph
    if stage == "rewriting" and custom_run:
        raise ValueError(
            "LLM rewriting is only available for the fixed exam analysis.")

    if stage == "rewriting" or (run_all and not custom_run):

        print("\n[07/07] Running LLM rewriting analysis")

        check_input(paths["llm_input"])
        check_input(paths["features"])
        check_input(paths["centroid"] / "analysis_config.json")

        load_module("07_LLM_analysis").main(
            input_path=paths["llm_input"],
            output_dir=paths["llm_output"],)


    # -------------------------------------------------------------------------
    # Stage 8: Generate report figures
    # -------------------------------------------------------------------------

    if stage == "figures":

        # Restrict figure generation to the fixed exam analysis
        if custom_run:
            raise ValueError(
                "Report figures are only available for the fixed exam analysis.")

        if download or overwrite:
            raise ValueError(
                "Report figure generation must be run independently.")

        print("\n[08] Generating report figures")

        load_module("08_report_figures").main()

    print("\nPipeline completed successfully.")


# =============================================================================
# Parser
# =============================================================================

def setup_parser():
    """Set up command-line arguments for the NLP pipeline."""

    parser = argparse.ArgumentParser(
        description="Run the arXiv NLP analysis pipeline.")

    # Select one pipeline operation
    stages = parser.add_mutually_exclusive_group()

    stages.add_argument(
        "--all",
        action="store_const",
        const="all",
        dest="stage",
        help="Run analysis stages 03–07 using existing datasets.")

    stages.add_argument(
        "--prepare",
        action="store_const",
        const="prepare",
        dest="stage",
        help="Prepare and sample raw arXiv data.")

    stages.add_argument(
        "--features",
        action="store_const",
        const="features",
        dest="stage",
        help="Extract linguistic features.")

    stages.add_argument(
        "--analyze",
        action="store_const",
        const="analysis",
        dest="stage",
        help="Run descriptive feature analysis.")

    stages.add_argument(
        "--centroid",
        action="store_const",
        const="centroid",
        dest="stage",
        help="Run historical centroid analysis.")

    stages.add_argument(
        "--statistics",
        action="store_const",
        const="statistics",
        dest="stage",
        help="Run statistical testing.")

    stages.add_argument(
        "--rewriting",
        action="store_const",
        const="rewriting",
        dest="stage",
        help="Run the fixed LLM rewriting experiment.")

    stages.add_argument(
        "--figures",
        action="store_const",
        const="figures",
        dest="stage",
        help="Generate report figures for the fixed exam analysis.")
    
    # Optional raw data download
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download raw arXiv data as a separate operation.")

    # Select arXiv category
    parser.add_argument(
        "--category",
        choices=tuple(config.CATEGORY_DIRS),
        default=config.ARXIV_CATEGORY,
        help="arXiv category to process (default: quant-ph).")

    # Separate custom quant-ph analysis from exam results
    parser.add_argument(
        "--custom",
        action="store_true",
        help="Use custom prepared data and separate output directories.")

    # Explicitly allow replacing downloaded or prepared data
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing raw or prepared data.")

    return parser


# =============================================================================
# Main
# =============================================================================

def main(stage=None, download=False, category=config.ARXIV_CATEGORY,
         custom=False, overwrite=False):
    """
    Run the requested pipeline operation.
    """

    return run_pipeline(
        stage=stage,
        download=download,
        category=category,
        custom=custom,
        overwrite=overwrite)


# Run from command line
if __name__ == "__main__":
    parser = setup_parser()
    args = parser.parse_args()

    if args.stage is None and not args.download:
        parser.error("Select a pipeline stage or use --download.")

    main(
        stage=args.stage,
        download=args.download,
        category=args.category,
        custom=args.custom,
        overwrite=args.overwrite)
