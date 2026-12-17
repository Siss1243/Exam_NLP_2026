"""
Structural feature extraction
-----------------------------
Extract structural features from English academic texts.

Features
--------
- Mean sentence length
- Mean dependency length
- Lexical overlap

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
from .lexical import get_word_tokens, CONTENT_POS_TAGS


# =============================================================================
# Feature Functions
# =============================================================================


def calculate_mean_sentence_length(doc, excluded_tokens=None):
    """
    Calculate the mean number of valid word tokens per sentence.

    Sentence boundaries are determined by spaCy.
    Excluded tokens are omitted from word counts.
    """

    # Require sentences boundaries
    if not doc.has_annotation("SENT_START"):
        raise ValueError(
            "Mean sentence length requires sentence boundaries.")

    # Count valid words in each sentence
    sentence_lengths = [
        len(get_word_tokens(sent, excluded_tokens))
        for sent in doc.sents]

    # Return NaN for documents without valid words
    if not sentence_lengths or sum(sentence_lengths) == 0:
        return math.nan

    # Calculate average sentence length
    return sum(sentence_lengths) / len(sentence_lengths)



def calculate_mean_dependency_length(doc, excluded_tokens=None):
    """
    Calculate mean dependency length between valid word tokens.

    Uses absolute token distance between syntactic heads
    and dependents. ROOT and invalid tokens are excluded.
    """

    # Require dependency annotations
    if not doc.has_annotation("DEP"):
        raise ValueError(
            "Mean dependency length requires dependency parsing.")

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Store valid token positions for efficient lookup
    valid_indices = {token.i for token in words}

    # Calculate distances for eligible dependency relations
    distances = []

    for token in words:

        # Ignore ROOT and relations to excluded tokens
        if token.dep_ == "ROOT" or token.head.i not in valid_indices:
            continue

        # Measure distance in the original token sequence
        distance = abs(token.i - token.head.i)
        distances.append(distance)

    # Return NaN if no valid dependency relations exist
    if not distances:
        return math.nan

    # Calculate mean dependency distance
    return sum(distances) / len(distances)



def calculate_lexical_overlap(doc, excluded_tokens=None):
    """
    Calculate mean lexical overlap between adjacent sentences.

    Uses Jaccard similarity of unique content-word lemmas.
    Returns NaN if fewer than two sentences are available.
    """

    # Require sentence boundaries, POS tags, and lemmas
    for annotation in ("SENT_START", "POS", "LEMMA"):
        if not doc.has_annotation(annotation):
            raise ValueError(
                f"Lexical overlap requires {annotation} annotations.")

    # Represent each sentence as a set of content-word lemmas
    sentence_lemmas = []

    for sent in doc.sents:
        words = get_word_tokens(
            sent,
            excluded_tokens=excluded_tokens)

        lemmas = {
            token.lemma_.casefold()
            for token in words
            if token.pos_ in CONTENT_POS_TAGS}

        sentence_lemmas.append(lemmas)

    # At least two sentences are required
    if len(sentence_lemmas) < 2:
        return math.nan

    # Calculate overlap for adjacent sentence pairs
    overlap_values = []

    for first, second in zip(
        sentence_lemmas,
        sentence_lemmas[1:]):
        union = first | second

        # Skip pairs without content words in either sentence
        if not union:
            continue

        intersection = first & second
        overlap_values.append(
            len(intersection) / len(union))

    # Return NaN if no sentence pairs could be evaluated
    if not overlap_values:
        return math.nan

    # Average the adjacent-sentence overlap scores
    return sum(overlap_values) / len(overlap_values)
