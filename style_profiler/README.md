# Linguistic Style Profiler

**Stylistic feature extraction for English academic prose**

Sissel Højgaard Vang-Pedersen · Aarhus University · 2026

## Overview

The Linguistic Style Profiler is a modular NLP tool designed to quantify stylistic characteristics of English academic prose through interpretable linguistic features.

Drawing on established categories of stylometric features (Cammarota et al., 2024), feature selection was guided by four considerations:

- Theoretical relevance to academic prose.
- Established use in stylometric research.
- Linguistic interpretability.
- Suitability for the quantification and decomposition of stylistic dispersion.

The profiler extracts 15 linguistic features across four stylistic dimensions: lexical, structural, grammatical, and punctuation-related characteristics.

The profiler operates independently of the accompanying analysis pipeline and can be applied to individual texts or larger text corpora.

## Module structure

```
style_profiler/
├── README.md
├── __init__.py
├── profiler.py          # Feature extraction orchestre
├── lexical.py           # Lexical feature calculations
├── structural.py        # Structural feature calculations
├── grammatical.py       # Grammatical feature calculations
└── punctuation.py       # Punctuation feature calculations
```


## 1. Linguistic features

### Lexical features

| Feature | Output column | Operationalization |
|---|---|---|
| Moving-average type-token ratio (MATTR) | `mattr` | Mean type-token ratio across overlapping fixed-length word windows. |
| Content word ratio | `content_word_ratio` | Proportion of valid words classified as content words. |
| Mean word length | `mean_word_length` | Mean number of characters per valid word. |

### Structural features

| Feature | Output column | Operationalization |
|---|---|---|
| Mean sentence length | `mean_sentence_length` | Mean number of valid words per sentence. |
| Mean dependency length | `mean_dependency_length` | Mean absolute token-index distance between syntactically dependent words and their heads. |
| Lexical overlap | `lexical_overlap` | Mean Jaccard similarity between content-word lemma sets in adjacent sentences. |

### Grammatical features

| Feature | Output column | Operationalization |
|---|---|---|
| Noun ratio | `noun_ratio` | Proportion of valid words tagged as common nouns. |
| Verb ratio | `verb_ratio` | Proportion of valid words tagged as lexical verbs. |
| Adjective ratio | `adjective_ratio` | Proportion of valid words tagged as adjectives. |
| Passive rate | `passive_rate` | Proportion of eligible sentences containing a detected passive construction. |
| First-person pronoun rate | `first_person_pronoun_rate` | Proportion of valid words matching predefined first-person forms. |
| POS n-gram entropy | `pos_ngram_entropy` | Shannon entropy of observed part-of-speech n-gram frequencies. |

### Punctuation features

| Feature | Output column | Operationalization |
|---|---|---|
| Comma rate | `comma_rate` | Number of comma characters per 100 valid words. |
| Dash rate | `dash_rate` | Number of ASCII hyphen/dash characters per 100 valid words. |
| Parenthesis rate | `parenthesis_rate` | Number of matched round-parenthesis pairs per 100 valid words. |


## 2. Configuration

The profiler can be configured through the constructor of the `LinguisticProfiler` class.

| Parameter | Default | Description |
|---|---|---|
| `model` | `"en_core_web_sm"` | Installed spaCy language model. |
| `batch_size` | `128` | Number of texts processed per spaCy batch. |
| `pos_ngram_size` | `2` | Number of POS tags per n-gram. |
| `mattr_window` | `50` | Number of valid words per MATTR window. |
| `excluded_tokens` | `None` | Optional iterable of token forms excluded from word-based feature calculations. |

All 15 features are extracted for every input text. The feature set and output column order are fixed.

## 3. Usage

### Dependencies

The profiler requires Python, spaCy, pandas, tqdm, and a compatible English spaCy language model.

For the present study, see the [repository README](../README.md) for environment setup.

The profiler does not perform corpus-specific text normalization, length-based filtering, sampling, or statistical analysis. Such procedures should be defined separately according to the requirements of the intended application.

The following examples should be executed from the repository root with dependencies activated.

### Basic usage

Import and initialize the profiler:

```python
from style_profiler.profiler import LinguisticProfiler

profiler = LinguisticProfiler()
```

Extract linguistic features from a collection of texts:

```python
texts = [
    "We investigate the relationship between language and cognition.",
    "The relationship between language and cognition was investigated."]

features = profiler.transform(texts)

print(features)
```

The profiler accepts an iterable of strings. 

```python
features = profiler.transform([text])
```

### Custom configuration

Profiler parameters can be specified during initialization (exampe represents the configurations used in the present study):

```python
profiler = LinguisticProfiler(
    model="en_core_web_sm",
    batch_size=128,
    pos_ngram_size=2,
    mattr_window=50,
    excluded_tokens={"MATEXPRESS"},)
```

### Corpus-level feature extraction

The profiler can be applied directly to a text column in a pandas DataFrame:

```python
import pandas as pd
from style_profiler.profiler import LinguisticProfiler

data = pd.read_csv("abstracts.csv")

profiler = LinguisticProfiler()

features = profiler.transform(
    data["abstract"],
    show_progress=True,)

features.to_csv("linguistic_features.csv", index=False)
```


## 4. Output

The `transform()` method returns a pandas DataFrame with:

- One row per input text.
- One column per linguistic feature.
- A fixed column order across all texts.
- The original input text order preserved.

Feature values are returned in their original measurement units. No feature standardization, imputation, or corpus-level aggregation is performed by the profiler. 

Undefined feature values are represented by `NaN` rather than zero.


## 4. Scope and limitations

The profiler was developed for English academic prose. Its application to other languages or text genres may require adaptation.

The extracted features is an operational representation of selected stylistic characteristics rather than an exhaustive representation of linguistic style. Individual features may remain sensitive to text length, scientific domain, and textual content.