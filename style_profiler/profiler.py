"""
Linguistic Profiler
-------------------
Extract interpretable linguistic features from English scientific abstracts.

Notes
-----
The profiler processes texts using spaCy and returns a
pandas DataFrame containing one row per input text.

All 15 linguistic features are calculated for every text.
Feature calculations are implemented in separate modules.
Undefined feature values are represented by NaN.
"""


# =============================================================================
# Imports
# =============================================================================

#External imports
import pandas as pd
import spacy
from collections.abc import Sized
from tqdm.auto import tqdm

# Local imports
from .lexical import (
    calculate_mattr,
    calculate_content_word_ratio,
    calculate_mean_word_length,)

from .structural import (
    calculate_mean_sentence_length,
    calculate_mean_dependency_length,
    calculate_lexical_overlap,)

from .grammatical import (
    calculate_noun_ratio,
    calculate_verb_ratio,
    calculate_adjective_ratio,
    calculate_passive_rate,
    calculate_first_person_pronoun_rate,
    calculate_pos_ngram_entropy,)

from .punctuation import (
    calculate_comma_rate,
    calculate_dash_rate,
    calculate_parenthesis_rate,)


# =============================================================================
# Constants
# =============================================================================

AVAILABLE_FEATURES = (
    # Lexical
    "mattr",
    "content_word_ratio",
    "mean_word_length",

    # Structural
    "mean_sentence_length",
    "mean_dependency_length",
    "lexical_overlap",

    # Grammatical
    "noun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "passive_rate",
    "first_person_pronoun_rate",
    "pos_ngram_entropy",

    # Punctuation
    "comma_rate",
    "dash_rate",
    "parenthesis_rate",)

# =============================================================================
# Linguistic Profiler
# =============================================================================

class LinguisticProfiler:
    """
    Extract 15 linguistic features from English texts.

    Parameters
    ----------
    model : str
        Name of an installed spaCy language model.
    batch_size : int
        Number of texts processed per spaCy batch.
    pos_ngram_size : int
        Number of POS tags in each n-gram.
    mattr_window : int
        Fixed token window used for MATTR.
    excluded_tokens : iterable of str or None
        Tokens excluded from feature calculations.
    """

    def __init__(
        self,
        model="en_core_web_sm",
        batch_size=128,
        pos_ngram_size=2,
        mattr_window=50,
        excluded_tokens=None,):

        # ---------------------------------------------------------------------
        # Validate configuration
        # ---------------------------------------------------------------------

        # Validate positive integer parameters
        for name, value in (
            ("batch_size", batch_size),
            ("pos_ngram_size", pos_ngram_size),
            ("mattr_window", mattr_window),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{name} must be a positive integer.")

        # Validate model name
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                "model must be a non-empty string.")

        # Validate excluded tokens
        if excluded_tokens is None:
            excluded_tokens = ()

        if isinstance(excluded_tokens, str):
            raise TypeError(
                "excluded_tokens must be an iterable of strings.")

        excluded_tokens = tuple(excluded_tokens)

        if not all(
            isinstance(token, str)
            for token in excluded_tokens):
            raise TypeError("All excluded_tokens must be strings.")

        # ---------------------------------------------------------------------
        # Store configuration
        # ---------------------------------------------------------------------

        self.model = model
        self.batch_size = batch_size
        self.pos_ngram_size = pos_ngram_size
        self.mattr_window = mattr_window

        # Normalize excluded tokens for case-insensitive matching
        self.excluded_tokens = {
            token.casefold()
            for token in excluded_tokens}

        # Use the complete, fixed feature set
        self.active_features = AVAILABLE_FEATURES

        # ---------------------------------------------------------------------
        # Load language model
        # ---------------------------------------------------------------------

        # Disable NER because the features do not require it
        self.nlp = spacy.load(self.model,disable=["ner"])

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _extract_features(self, doc):
        """Calculate all 15 features for one spaCy document."""

        # Lexical Features

        features = {
            "mattr": calculate_mattr(
                doc,
                window_size=self.mattr_window,
                excluded_tokens=self.excluded_tokens),

            "content_word_ratio": calculate_content_word_ratio(
                doc,
                excluded_tokens=self.excluded_tokens),

            "mean_word_length": calculate_mean_word_length(
                doc,
                excluded_tokens=self.excluded_tokens),


            # Structural Features

            "mean_sentence_length": calculate_mean_sentence_length(
                doc,
                excluded_tokens=self.excluded_tokens),

            "mean_dependency_length": calculate_mean_dependency_length(
                doc,
                excluded_tokens=self.excluded_tokens),

            "lexical_overlap": calculate_lexical_overlap(
                doc,
                excluded_tokens=self.excluded_tokens),


            # Grammatical Features

            "noun_ratio": calculate_noun_ratio(
                doc,
                excluded_tokens=self.excluded_tokens),

            "verb_ratio": calculate_verb_ratio(
                doc,
                excluded_tokens=self.excluded_tokens),

            "adjective_ratio": calculate_adjective_ratio(
                doc,
                excluded_tokens=self.excluded_tokens),

            "passive_rate": calculate_passive_rate(
                doc,
                excluded_tokens=self.excluded_tokens),

            "first_person_pronoun_rate": (
                calculate_first_person_pronoun_rate(
                    doc,
                    excluded_tokens=self.excluded_tokens)),

            "pos_ngram_entropy": calculate_pos_ngram_entropy(
                doc,
                n=self.pos_ngram_size,
                excluded_tokens=self.excluded_tokens),


            # Punctuation Features

            "comma_rate": calculate_comma_rate(
                doc,
                excluded_tokens=self.excluded_tokens),

            "dash_rate": calculate_dash_rate(
                doc,
                excluded_tokens=self.excluded_tokens),

            "parenthesis_rate": calculate_parenthesis_rate(
                doc,
                excluded_tokens=self.excluded_tokens),}

        return features

    # =========================================================================
    # Overall
    # =========================================================================

    def transform(self, texts, show_progress=False):
        """
        Extract linguistic features from an iterable of English texts.

        Returns one DataFrame row per input text, preserving input order.
        """

        # Reject a single string instead of an iterable of texts
        if isinstance(texts, str):
            raise TypeError(
                "texts must be an iterable of strings, "
                "not a single string.")

        # Determine total number of texts when available
        total = len(texts) if isinstance(texts, Sized) else None

        # Validate text values before spaCy processing
        def validated_texts():
            for index, text in enumerate(texts):
                if not isinstance(text, str):
                    raise TypeError(
                        f"Text at position {index} must be a string.")
                yield text

        # Process texts in batches
        docs = self.nlp.pipe(
            validated_texts(),
            batch_size=self.batch_size)

        # Display progress during feature extraction
        if show_progress:
            docs = tqdm(
                docs,
                total=total,
                desc="Extracting features",
                unit="abstract")

        # Extract features for each document
        rows = [
            self._extract_features(doc)
            for doc in docs]

        # Preserve the predefined feature column order
        return pd.DataFrame(
            rows,
            columns=AVAILABLE_FEATURES)
