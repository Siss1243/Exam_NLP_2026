"""
Grammatical feature extraction
------------------------------
Extract grammatical features from English academic texts.

Features
--------
- Noun ratio
- Verb ratio
- Adjective ratio
- Passive rate
- First-person pronoun rate
- POS n-gram entropy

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
from collections import Counter

# Local imports
from .lexical import get_word_tokens


# =============================================================================
# Constants
# =============================================================================

FIRST_PERSON_PRONOUNS = {
    "i", "me", "my", "mine", "myself",
    "we", "us", "our", "ours", "ourselves",}

# =============================================================================
# Helper Functions
# =============================================================================

def get_pos_ngrams(sequence, n):
    """Return consecutive POS n-grams from a tag sequence."""

    # Only complete n-grams are included
    return [
        tuple(sequence[i:i + n])
        for i in range(len(sequence) - n + 1)]

# =============================================================================
# Feature Functions
# =============================================================================

def calculate_noun_ratio(doc, excluded_tokens=None):
    """
    Calculate the proportion of common nouns in a text.
    """
    # Require POS annotations
    if not doc.has_annotation("POS"):
        raise ValueError(
            "Noun ratio requires POS-tagged text.")

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Return NaN for texts without valid words
    if not words:
        return math.nan

    # Count common nouns
    noun_count = sum(
        token.pos_ == "NOUN"
        for token in words)

    # Normalize by the total number of valid words
    return noun_count / len(words)



def calculate_verb_ratio(doc, excluded_tokens=None):
    """
    Calculate the proportion of lexical verbs in a text
    """

    # Require POS annotations
    if not doc.has_annotation("POS"):
        raise ValueError(
            "Verb ratio requires POS-tagged text.")

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens )

    # Return NaN for texts without valid words
    if not words:
        return math.nan

    # Count lexical verbs
    verb_count = sum(
        token.pos_ == "VERB"
        for token in words)

    # Normalize by the total number of valid words
    return verb_count / len(words)



def calculate_adjective_ratio(doc, excluded_tokens=None):
    """
    calculate the proportion of adjectives in a text.
    """

    # Require POS annotations
    if not doc.has_annotation("POS"):
        raise ValueError(
            "Adjective ratio requires POS-tagged text.")

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Return NaN for texts without valid words
    if not words:
        return math.nan

    # Count adjectives
    adjective_count = sum(
        token.pos_ == "ADJ"
        for token in words)

    # Normalize by the total number of valid words
    return adjective_count / len(words)




def calculate_passive_rate(doc, excluded_tokens=None):
    """
    Calculate the proportion of sentences containing passive voice.

    Detects passive constructions using spaCy dependency labels.
    Each sentence contributes at most one passive occurrence.
    """

    # Require dependency parsing and sentence boundaries
    if not doc.has_annotation("DEP"):
        raise ValueError(
            "Passive rate requires dependency parsing.")

    if not doc.has_annotation("SENT_START"):
        raise ValueError(
            "Passive rate requires sentence boundaries.")

    # Count valid sentences and passive constructions
    sentence_count = 0
    passive_count = 0

    for sent in doc.sents:

        # Select valid word tokens
        words = get_word_tokens(
            sent,
            excluded_tokens=excluded_tokens)

        if not words:
            continue

        sentence_count += 1

        # identify passive subjects or auxiliaries
        has_passive = any(
            token.dep_ in {"nsubjpass", "auxpass"}
            for token in words)

        if has_passive:
            passive_count += 1

    #Return NaN if no valid sentences are available
    if sentence_count == 0:
        return math.nan

    # Normalize by the number of valid sentences
    return passive_count / sentence_count




def calculate_first_person_pronoun_rate(doc, excluded_tokens=None):
    """
    Calculate the proportion of first-person pronouns.

    Includes singular and plural first-person forms,
    including possessive determiners.
    """

    # Select valid word tokens
    words = get_word_tokens(
        doc,
        excluded_tokens=excluded_tokens)

    # Return NaN for texts without valid words
    if not words:
        return math.nan

    # Count first-person pronoun forms
    pronoun_count = sum(
        token.text.casefold() in FIRST_PERSON_PRONOUNS
        for token in words)

    # Normalize by the total number of valid word tokens
    return pronoun_count / len(words)




def calculate_pos_ngram_entropy(
    doc,
    n=2,
    excluded_tokens=None,):
    
    """
    Calculate Shannon entropy of POS n-gram frequencies.

    POS n-grams are constructed within sentence boundaries.
    Excluded tokens act as boundaries between sequences.
    Returns NaN if no valid n-grams are available.
    """

    # Validate n-gram size
    if type(n) is not int or n < 1:
        raise ValueError(
            "n must be a positive integer.")

    # Require POS annotations and sentence boundaries
    if not doc.has_annotation("POS"):
        raise ValueError(
            "POS n-gram entropy requires POS-tagged text.")

    if not doc.has_annotation("SENT_START"):
        raise ValueError(
            "POS n-gram entropy requires sentence boundaries.")

    # Normalize excluded tokens
    excluded = {
        word.casefold()
        for word in (excluded_tokens or ())}

    # Store all observed POS n-grams
    pos_ngrams = []

    for sent in doc.sents:
        sequence = []

        for token in sent:

            # Split sequences at excluded tokens
            if token.text.casefold() in excluded:
                pos_ngrams.extend(
                    get_pos_ngrams(sequence, n))
                sequence = []
                continue

            # Ignore punctuation and non-alphabetic tokens
            if not token.is_alpha:
                continue

            # Keep POS tags for valid word tokens
            sequence.append(token.pos_)

        # Process the final sequence in each sentence
        pos_ngrams.extend(
            get_pos_ngrams(sequence, n))

    # Return NaN if no POS n-grams were observed
    if not pos_ngrams:
        return math.nan

    # Count occurrences of each POS n-gram
    frequencies = Counter(pos_ngrams)
    total = len(pos_ngrams)

    # Calculate Shannon entropy in bits
    entropy = -sum(
        (count / total) * math.log2(count / total)
        for count in frequencies.values())

    return entropy

