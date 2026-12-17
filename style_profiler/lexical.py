"""
Lexical feature extraction
--------------------------
Extract lexical features from English academic texts.

Features
--------
- Moving-average type-token ratio (MATTR)
- Content word ratio
- Mean word length

Notes
-----
Features are calculated from spaCy-annotated documents.
Undefined values are represented by NaN.
"""

# =============================================================================
# Imports
# =============================================================================

# External imports
import math

# Local imports


# =============================================================================
# Constants
# =============================================================================

CONTENT_POS_TAGS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}

# =============================================================================
# Helper Functions
# =============================================================================

def get_word_tokens(doc, excluded_tokens=None):
    """Return alphabetic tokens excluding specified tokens."""

    # Normalize excluded tokens for case-insensitive matching
    excluded = {
        word.casefold()
        for word in (excluded_tokens or ())}

    # Keep alphabetic tokens and remove excluded tokens
    return [
        token
        for token in doc
        if token.is_alpha
        and token.text.casefold() not in excluded]


# =============================================================================
# Feature Functions
# =============================================================================

def calculate_mattr(doc, window_size=50, excluded_tokens=None):
    """
    Calculate moving-average type-token ratio (MATTR).

    Uses lowercase word forms and a fixed token window.
    Returns NaN if fewer tokens than the window size are available.
    """

     # Validate the window size
    if type(window_size) is not int or window_size < 1:
        raise ValueError(
            "window_size must be a positive integer.")

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Normalize word forms for type comparison
    word_forms = [
        token.text.casefold()
        for token in words]

    # Require a complete window
    if len(word_forms) < window_size:
        return math.nan

    # Calculate TTR for each overlapping window
    ttr_values = []

    for start in range(len(word_forms) - window_size + 1):
        window = word_forms[start:start + window_size]

        # Count unique word forms
        unique_types = len(set(window))
        ttr = unique_types / window_size

        ttr_values.append(ttr)

    # Return the mean window-level TTR
    return sum(ttr_values) / len(ttr_values)


def calculate_content_word_ratio(doc, excluded_tokens=None):
    """
    Calculate the proportion of content words in a text.

    Content words include nouns, proper nouns, verbs,
    adjectives, and adverbs. Auxiliary verbs are excluded.
    """

    # Require POS annotations from the language model
    if not doc.has_annotation("POS"):
        raise ValueError(
            "Content word ratio requires POS-tagged text.")

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Return NaN for texts without valid words
    if not words:
        return math.nan

    # Count words belonging to content POS categories
    content_count = sum(
        token.pos_ in CONTENT_POS_TAGS
        for token in words)

    # Normalize by the number of valid word tokens
    return content_count / len(words)


def calculate_mean_word_length(doc, excluded_tokens=None):
    """
    Calculate the mean number of characters per valid word token.

    Uses original word forms and excludes punctuation,
    numeric tokens, and specified placeholders.
    """

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Return NaN for texts without valid words
    if not words:
        return math.nan

    # Count characters across all valid words
    total_characters = sum(
        len(token.text)
        for token in words)

    # Calculate the average word length
    return total_characters / len(words)
