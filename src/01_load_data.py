"""
arXiv Data Loading
------------------
Download, extract, and summarize arXiv research abstracts
for selected scientific categories.

Notes
-----
Extracted datasets are stored as category-specific raw CSV files.


Usage
--------
Download and extract quantum physics abstracts:
    python -m src.01_load_data --category quant-ph --download

Summarize an existing raw dataset:
    python -m src.01_load_data --category quant-ph

Run through master:
    python master.py --download --category quant-ph
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import kagglehub

# Local imports
import config


# =============================================================================
# PATHS
# =============================================================================

#  arXiv metadata filename
SOURCE_FILENAME = config.ARXIV_DATA_PATH

# Directory for category-specific raw datasets
RAW_DIR = config.DATA_DIR / "raw"


# =============================================================================
# Functions
# =============================================================================

def get_arxiv_dataset():
    """
    Download the latest arXiv metadata dataset from KaggleHub.
    """

    print("Downloading the arXiv dataset from KaggleHub.")

    # Download the latest dataset to a temporary project directory
    download_dir = config.DATA_DIR / "kaggle_download"

    dataset_dir = Path(
        kagglehub.dataset_download(
            config.ARXIV_DATASET,
            output_dir=str(download_dir),
            force_download=True,))

    # Construct the path to the metadata file
    dataset_path = dataset_dir / SOURCE_FILENAME

    print(f"arXiv dataset downloaded: {dataset_path}")

    return dataset_path


def extract_category(dataset_path, category="quant-ph", overwrite=False):
    """
    Extract and save arXiv records belonging to the selected category.
    """

    print(f"Extracting arXiv category: {category}")

    # Define category-specific output paths
    category_dir = RAW_DIR / config.CATEGORY_DIRS[category]
    output_path = category_dir / "abstracts.csv"
    temporary_path = category_dir / "abstracts.tmp.csv"

    # Protect existing raw datasets
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Raw dataset already exists: {output_path}. "
            "Enable overwrite to replace it.")

    category_dir.mkdir(parents=True, exist_ok=True)

    # Define the metadata fields to preserve
    columns = [
        "id",
        "title",
        "abstract",
        "categories",
        "versions",
        "update_date",]

    n_saved = 0

    # Open the JSONL input and CSV output files
    try:
        with (
            dataset_path.open("r", encoding="utf-8") as input_file,
            temporary_path.open(
                "w",
                encoding="utf-8",
                newline="",) as output_file,):
            writer = csv.DictWriter(
                output_file,
                fieldnames=columns)

            writer.writeheader()

            for line in input_file:

                # Parse each arXiv metadata record
                paper = json.loads(line)

                # Match the selected scientific category
                categories = paper.get("categories", "").split()

                if category != "all" and category not in categories:
                    continue

                # Preserve the original metadata fields
                record = {
                    column: paper.get(column, "")
                    for column in columns}

                # Serialize version history for CSV storage
                record["versions"] = json.dumps(
                    paper.get("versions", []),
                    ensure_ascii=False)

                writer.writerow(record)
                n_saved += 1

        # Reject an empty category extraction
        if n_saved == 0:
            raise ValueError(
                f"No abstracts found for category: {category}")

        # Publish the completed dataset
        temporary_path.replace(output_path)

    finally:
        # Remove incomplete temporary output after failure
        temporary_path.unlink(missing_ok=True)

    print(
        f"Saved {n_saved:,} abstracts for category "
        f"{category} to {output_path}")

    return output_path


def write_metadata(dataset_path, category, source_path):
    """
    Save metadata describing the extracted arXiv dataset
    """

    print("Writing dataset metadata.")

    # Document the dataset source and extraction settings
    metadata = {
        "source": config.ARXIV_DATASET,
        "source_file": source_path.name,
        "category": category,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "format": "csv",
        "year_filter": None,
        "length_filter": None,
        "sampling": None,}

    # Save metadata in the same directory as the extracted CSV
    metadata_path = dataset_path.parent / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print(f"Metadata saved: {metadata_path}")

    return metadata_path


def summarize_data(dataset_path, category):
    """
    Summarize the extracted arXiv dataset
    """

    print("Summarizing extracted dataset.")

    n_articles = 0
    n_empty_abstracts = 0
    word_counts = []
    years = []

    # Read the extracted CSV one article at a time
    with Path(dataset_path).open(
        "r", encoding="utf-8", newline="") as file:

        reader = csv.DictReader(file)

        for paper in reader:
            n_articles += 1

            # Count abstract words without modifying the text
            abstract = paper.get("abstract", "") or ""
            word_count = len(abstract.split())

            if word_count == 0:
                n_empty_abstracts += 1
            else:
                word_counts.append(word_count)

            # Extract the year of the first arXiv version
            versions = json.loads(paper.get("versions", "[]"))

            if versions:
                created = versions[0].get("created", "")

                try:
                    year = datetime.strptime(
                        created, "%a, %d %b %Y %H:%M:%S %Z"
                    ).year
                    years.append(year)
                except ValueError:
                    pass

    # Calculate summary statistics
    median_words = median(word_counts) if word_counts else None
    first_year = min(years) if years else None
    last_year = max(years) if years else None

    file_size_mb = Path(dataset_path).stat().st_size / (1024 ** 2)

    # Display summary in the terminal
    print("=" * 55)
    print("ARXIV DATASET SUMMARY")
    print("=" * 55)
    print(f"Category:          {category}")
    print(f"Articles:          {n_articles:,}")
    print(f"Years:             {first_year}–{last_year}")
    print(f"Median words:      {median_words}")
    print(f"Empty abstracts:   {n_empty_abstracts}")
    print(f"File size:         {file_size_mb:.1f} MB")
    print(f"Saved to:          {dataset_path}")
    print("=" * 55)

    return {
        "category": category,
        "n_articles": n_articles,
        "first_year": first_year,
        "last_year": last_year,
        "median_words": median_words,
        "n_empty_abstracts": n_empty_abstracts,
        "file_size_mb": round(file_size_mb, 1),}


# =============================================================================
# Parser
# =============================================================================

def setup_argparser():
    """
    Set up command-line arguments for loading arXiv abstracts.
    """

    parser = argparse.ArgumentParser(
        description="Load arXiv abstracts for a selected research category.")

    # Select the scientific category
    parser.add_argument(
        "--category",
        type=str,
        choices=config.CATEGORIES,
        default=config.ARXIV_CATEGORY,
        help="arXiv category to extract or summarize.")

    # Download the latest arXiv metadata dataset
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the latest arXiv metadata from KaggleHub.")

    # Allow replacement of an existing raw dataset
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing category-specific raw dataset.")

    return parser

# =============================================================================
# Main
# =============================================================================

def main(category=None, download=False, overwrite=False):
    """
    Load and summarize raw arXiv data for the selected category.
    """

    # Use the configured default category
    if category is None:
        category = config.ARXIV_CATEGORY

    # Validate category and command options
    if category not in config.CATEGORIES:
        raise ValueError(
            f"Unsupported arXiv category: {category}")

    if overwrite and not download:
        raise ValueError(
            "overwrite requires download=True.")

    # Define the category-specific raw dataset path
    dataset_path = (
        RAW_DIR
        / config.CATEGORY_DIRS[category]
        / "abstracts.csv")

    if download:

        # Prevent unnecessary downloads and accidental replacement
        if dataset_path.exists() and not overwrite:
            raise FileExistsError(
                f"Raw dataset already exists: {dataset_path}. "
                "Use --overwrite to replace it.")

        # Download the latest arXiv metadata
        arxiv_path = get_arxiv_dataset()

        # Extract the selected category
        dataset_path = extract_category(
            dataset_path=arxiv_path,
            category=category,
            overwrite=overwrite)

        # Document the source and extraction settings
        write_metadata(
            dataset_path=dataset_path,
            category=category,
            source_path=arxiv_path)

    else:

        # Require an existing raw dataset
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Raw dataset not found: {dataset_path}. "
                "Use --download to retrieve it.")

    # Summarize the selected dataset without modifying it
    return summarize_data(
        dataset_path=dataset_path,
        category=category)


# Run from command line
if __name__ == "__main__":

    parser = setup_argparser()
    args = parser.parse_args()

    main(
        category=args.category,
        download=args.download,
        overwrite=args.overwrite)