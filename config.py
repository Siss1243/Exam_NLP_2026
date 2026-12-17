
"""
Project Configuration
---------------------
Central configuration for the NLP exam project.

Notes
-----
Historical analysis uses a fixed prepared dataset.
Data acquisition and preparation are separate from analysis.
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
from pathlib import Path

# =============================================================================
# Project paths
# =============================================================================

# Root directory of the repository
PROJECT_ROOT = Path(__file__).resolve().parent

# Main directories
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"
STYLE_PROFILER_DIR = PROJECT_ROOT / "style_profiler"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Original sample retained for reproducibility
SAMPLE_PATH = DATA_DIR / "exam_analyses" / "prepared_abstracts.csv"
REWRITTEN_PATH = DATA_DIR / "exam_analyses" / "abstracts_rewritten_2019.csv"

# =============================================================================
# dataset configurations
# =============================================================================

# arXiv dataset
ARXIV_DATASET = "Cornell-University/arxiv"
ARXIV_DATA_PATH = "arxiv-metadata-oai-snapshot.json"

# Scientific domain
ARXIV_CATEGORY = "quant-ph"

# Supported ofther scientific domains
CATEGORIES = ("quant-ph", "math.CO", "cs.LG", "all")

CATEGORY_DIRS = {
    "quant-ph": "quant",
    "math.CO": "math_co",
    "cs.LG": "cs_lg",
    "all": "all",}


# =============================================================================
# Text Filtering and Sampling
# =============================================================================

# Temporal coverage
START_YEAR = 2016
END_YEAR = 2026

# Random seed for reproducibility
RANDOM_SEED = 2000


# =============================================================================
# Linguistic Profiler Configuration
# =============================================================================

# spaCy language model
SPACY_MODEL = "en_core_web_sm"

# Number of texts processed per batch
BATCH_SIZE = 128

# Moving-average type-token ratio window
MATTR_WINDOW = 50

# Part-of-speech n-gram size
POS_NGRAM_SIZE = 2

# tokens excluded from linguistic feature extraction
EXCLUDED_TOKENS = {"MATEXPRESS"}

# Linguistic feature groups
FEATURE_GROUPS = {
    "lexical": (
        "mattr",
        "content_word_ratio",
        "mean_word_length",),

    "structural": (
        "mean_sentence_length",
        "mean_dependency_length",
        "lexical_overlap",),

    "grammatical": (
        "noun_ratio",
        "verb_ratio",
        "adjective_ratio",
        "passive_rate",
        "first_person_pronoun_rate",
        "pos_ngram_entropy",),

    "punctuation": (
        "comma_rate",
        "dash_rate",
        "parenthesis_rate",),}


# Complete linguistic feature set
FEATURES = tuple(
    feature
    for features in FEATURE_GROUPS.values()
    for feature in features)


# =============================================================================
# Analyses settings
# =============================================================================

# Stylistic feature standardization
SCALING_METHOD = "zscore"

# Reference data for standardization
SCALING_REFERENCE = "pooled"

# Primary measure of stylistic variation
DISTANCE_METRIC = "squared_euclidean"

# Independent feature exclusions for robustness analyses
ROBUSTNESS_FEATURE_EXCLUSIONS = {
    "without_pos_bigram_entropy": "pos_ngram_entropy",
    "without_dash_rate": "dash_rate",}

# Number of permutations for temporal trend testing
STAT_PERMUTATION_REPS = 10000


# =============================================================================
# LLM rewritten experiment
# =============================================================================

# Original publication year of rewritten abstracts
REWRITE_YEAR = 2019

# Number of original-rewritten abstract pairs
REWRITE_SAMPLE_SIZE = 300

# Number of paired bootstrap iterations
REWRITE_BOOTSTRAP_REPS = 10000