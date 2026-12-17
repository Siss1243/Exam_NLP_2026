
"""
Punctuation feature extraction
------------------------------
Extract punctuation features from English academic texts.

Features
--------
- Comma rate
- Dash rate
- Parenthesis rate

Notes
-----
Punctuation frequencies are normalized per 100 valid words.
Undefined values are represented by NaN.
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import math

# Local imports
from .lexical import get_word_tokens


# =============================================================================
# Constants
# =============================================================================

PUNCTUATION_SCALE = 100

# =============================================================================
# Helper Functions
# =============================================================================

def calculate_punctuation_rate(
    doc,
    punctuation_count,
    excluded_tokens=None,):
    """
    Calculate punctuation occurrences per 100 valid words.

    Returns NaN when the text contains no valid word tokens.
    """

    # Count valid words using shared token filtering
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Avoid division by zero
    if not words:
        return math.nan

    # Normalize punctuation count per 100 words
    return punctuation_count / len(words) * PUNCTUATION_SCALE

# =============================================================================
# Feature Functions
# =============================================================================

def calculate_comma_rate(doc, excluded_tokens=None):
    """Calculate the number of commas per 100 valid words."""

    # Count comma characters
    comma_count = doc.text.count(",")

    # Normalize by valid word count
    return calculate_punctuation_rate(
        doc,
        punctuation_count=comma_count,
        excluded_tokens=excluded_tokens)


def calculate_dash_rate(doc, excluded_tokens=None):
    """
    Calculate hyphen/dash characters per 100 valid words.
    """

    # Count normalized hyphen and dash characters
    dash_count = doc.text.count("-")

    # Normalize by valid word count
    return calculate_punctuation_rate(
        doc,
        punctuation_count=dash_count,
        excluded_tokens=excluded_tokens)


def calculate_parenthesis_rate(doc, excluded_tokens=None):
    """
    Calculate the number of matched parenthesis pairs per 100 words.
    """

    #Track unmatched opening parentheses
    open_count = 0
    pair_count = 0

    for char in doc.text:

        if char == "(":
            open_count += 1

        elif char == ")" and open_count > 0:

            # Match the closing parenthesis to an opening one
            open_count -= 1
            pair_count += 1

    # Normalize by valid word count
    return calculate_punctuation_rate(
        doc,
        punctuation_count=pair_count,
        excluded_tokens=excluded_tokens)