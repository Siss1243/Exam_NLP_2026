# Homogenization Without Uniformity

**A Feature-Based Investigation of Stylistic Homogenization in Academic Prose**

Natural Language Processing · MSc Cognitive Science · Aarhus University · Autumn 2026

Sissel Højgaard Vang-Pedersen

## Overview

This repository contains the practical product developed for the NLP exam 2026. 

The study investigates historical developments in stylistic dispersion within academic prose, the contribution of individual linguistic features and stylistic dimensions to these developments, and the effects of LLM rewriting on stylistic variation.

The product consists of two interconnected components:

- **Linguistic Style Profiler:** A modular and reusable NLP tool for extracting 15 interpretable stylistic features across four dimensions: lexical, structural, grammatical, and punctuation-related characteristics.
- **Analysis pipeline:** A configurable research pipeline that applies the profiler to corpus-based investigations of stylistic variation and homogenization.

The Linguistic Style Profiler is documented separately in [style_profiler/README.md](style_profiler/README.md).

The present repository supports both reproduction of the reported analyses and application of the analytical framework to alternative scientific domains.

## Repository structure

```
.
├── README.md
├── config.py                            # Central paths and analysis parameters
├── master.py                            # Pipeline orchestration
├── setup_env.sh                         # Python environment setup
├── requirements.txt                     # python dependencies
├── style_profiler/                      # Linguistic Style Profiler (feature extraction)
│   ├── README.md
│   ├── __init__.py
│   ├── profiler.py
│   ├── lexical.py
│   ├── structural.py
│   ├── grammatical.py
│   └── punctuation.py
├── src/                                 # Analysis pipeline
│   ├── 01_load_data.py                  # arXiv download and category extraction
│   ├── 02_prepare_data.py               # Text preprocessing and corpus balancing
│   ├── 03_extract_features.py           # Abstract-level feature extraction
│   ├── 04_feature_analysis.py           # Descriptive statistics and correlations
│   ├── 05_centroid_analysis.py          # Stylistic dispersion and robustness analyses
│   ├── 06_statistical_analysis.py       # Statistical testing and temporal trends
│   ├── 07_LLM_analysis.py               # LLM rewriting analysis
│   └── 08_report_figures.py             # Report figures
├── data/
│   └── exam_analyses/                   # Fixed study datasets
│       ├── prepared_abstracts.csv       # Preprocessed and balanced historical corpus
│       └── abstracts_rewritten_2019.csv # Paired original and LLM-rewritten abstracts
└── output/                              # Generated analysis results and figures
```


## 1. Environment setup

The pipeline was developed using Python 3.12. Linguistic feature extraction relies on spaCy and the English language model `en_core_web_sm`.

From the repository root, create a virtual environment and install the required dependencies:

```bash
bash setup_env.sh
source env/bin/activate
```

All subsequent commands should be executed from the repository root with the Python environment activated.

## 2. Data and configuration

### Data source

The historical corpus was constructed from the arXiv metadata dataset distributed through [Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv).

The present study uses version 312 of the dataset, accessed on November 18, 2026.

The historical analysis comprises 65,043 abstracts from the quantum physics category (`quant-ph`), covering submission years 2016–2026. Following preprocessing and length-based filtering, the corpus was balanced to include 5,913 abstracts per year.

The LLM rewriting experiment comprises 300 abstracts sampled from the 2019 historical corpus and their corresponding LLM-rewritten versions (data included).

### Fixed study datasets

The datasets underlying the reported analyses are stored in `data/exam_analyses/`.

| Dataset | Description |
|---|---|
| `prepared_abstracts.csv` | Preprocessed and temporally balanced historical corpus. |
| `abstracts_rewritten_2019.csv` | Paired original and LLM-rewritten abstracts. |

These datasets serve as fixed inputs for reproducing the present study. Reproduction therefore does not require downloading the original arXiv dataset, repeating corpus preparation, or regenerating the LLM-rewritten abstracts.


## 3. Analysis pipeline

The pipeline is organized into eight scripts, located in src/

Stages 01–06 constitute the general historical analysis pipeline. Stages 07–08 are restricted to the fixed study datasets and analytical configuration.

## 4. Running the pipeline

For complete overview of the available command-line arguments, run:

```bash
python master.py --help
```

### Reproducing the present study

To reproduce the analyses reported in the study, run:

```bash
python master.py --all
```

This executes stages 03–07 using the fixed study datasets.

To generate the corresponding report figures, subsequently run:

```bash
python master.py --figures
```

### Individual analysis stages

Individual stages can be executed separately, provided that their required input files are available.

```bash
python master.py --features
python master.py --analyze
python master.py --centroid
python master.py --statistics
python master.py --rewriting
python master.py --figures
```

### Running analyses on alternative scientific domains

The general historical analysis pipeline supports the following arXiv categories:

| Category | Scientific domain |
|---|---|
| `quant-ph` | Quantum Physics |
| `math.CO` | Combinatorics |
| `cs.LG` | Machine Learning |
| `all` | All available arXiv categories |

For example, to conduct a historical analysis of abstracts from the Combinatorics category, run:

```bash
python master.py --download --category math.CO
python master.py --prepare --category math.CO
python master.py --all --category math.CO
```
