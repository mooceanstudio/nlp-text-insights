# nlp-text-insights

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Dependencies](https://img.shields.io/badge/runtime%20deps-0-brightgreen)
![Tests](https://img.shields.io/badge/tests-69%20passing-success)
![Coverage](https://img.shields.io/badge/coverage-96%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-informational)

A self-contained **NLP text-analysis toolkit** in pure Python. Drop in any
document and get back sentiment, keywords, an extractive summary, readability
metrics, and structured entities — from a clean library API or a friendly CLI.

**No model downloads. No cloud calls. Zero runtime dependencies.** The
sentiment engine is a from-scratch Multinomial Naive Bayes classifier trained
on a small, human-readable corpus that ships inside the package, so results are
fully reproducible and the whole thing runs offline in milliseconds.

---

## Why it stands out

- **Trained ML, not just a lexicon.** Sentiment is a genuine Naive Bayes model
  (Laplace smoothing + negation handling), implemented from first principles —
  no `scikit-learn`, no `nltk`, no data files to fetch.
- **Every analyzer is independently usable** and independently tested.
- **Deterministic and fast** — the entire test suite runs in well under a
  second, and analyzing a page of prose is instantaneous.
- **Two output modes** — a polished plain-text report for humans and clean
  JSON for pipelines.

---

## Features

| Analyzer | What it does | Approach |
|---|---|---|
| **Sentiment** | Positive/negative label, confidence, signed polarity | Multinomial Naive Bayes trained on a bundled corpus, with negation scoping (`not good` → `not_good`) |
| **Keyword extraction** | Ranked topical keywords with weights | TF-IDF over per-sentence "documents", stop-word filtered |
| **Summarization** | Extractive summary that preserves reading order | Sentence salience via summed TF-IDF + positional bonus |
| **Readability** | Flesch Reading Ease & Flesch-Kincaid Grade | Heuristic syllable counting + classic formulas |
| **Entity extraction** | Emails, URLs, phones, money, dates, %, #tags, @mentions, proper nouns | Priority-ordered regexes with overlap resolution and offsets |
| **Statistics** | Word/sentence counts, lexical diversity | Tokenizer + counters |

---

## Tech stack

- **Language:** Python 3.9+ (standard library only at runtime)
- **Packaging:** `pyproject.toml` (setuptools), `src/` layout, console-script entry point
- **Testing:** `pytest` + `pytest-cov` (69 tests, 96% coverage)
- **Tooling:** `Makefile` for one-command setup, test, and demo

---

## Sample CLI output

```
============================================================
                    TEXT ANALYSIS REPORT
============================================================

SENTIMENT
------------------------------------------------------------
  Label       : POSITIVE
  Confidence  : 100.0%
  Polarity    : +1.000  [########################]

READABILITY
------------------------------------------------------------
  Flesch Reading Ease   : 54.7
  Flesch-Kincaid Grade  : 9.7
  Interpretation        : Fairly difficult (10th-12th grade)

TOP KEYWORDS
------------------------------------------------------------
   1. customer              0.931 [################] (x1)
   2. fantastic             0.931 [################] (x1)
   3. aurora                0.597 [##########------] (x2)

ENTITIES
------------------------------------------------------------
  money       : $1,299
  email       : help@northwind-electronics.com
  phone       : +1 (555) 482-1900
  url         : https://www.northwind-electronics.com

EXTRACTIVE SUMMARY
------------------------------------------------------------
  * The Aurora X2 laptop is a genuinely impressive machine for the price.
  * Setup was smooth and the display is gorgeous, with vivid colors ...
============================================================
```

---

## Getting started

### Requirements

- Python 3.9 or newer

### Install

```bash
git clone <your-fork-url> nlp-text-insights
cd nlp-text-insights

# One command: create a venv and install the package + dev tools
make install
```

<details>
<summary>Prefer manual setup (no Make)?</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```
</details>

### Run the CLI

```bash
# Analyze the bundled sample (text report)
nlp-insights analyze samples/review.txt

# JSON output, top 15 keywords, 5-sentence summary
nlp-insights analyze article.txt --format json --keywords 15 --summary-sentences 5

# Read from stdin
echo "Great product, but the support was terrible." | nlp-insights analyze -

# Write the report to a file
nlp-insights analyze samples/review.txt -o report.txt
```

Or without installing the console script:

```bash
python -m nlp_insights.cli analyze samples/review.txt
```

### Use as a library

```python
from nlp_insights import analyze_text, render_text, render_json

text = open("article.txt", encoding="utf-8").read()
report = analyze_text(text, top_keywords=10, summary_sentences=3)

print(render_text(report))          # human-friendly report
print(render_json(report))          # JSON string
data = report.as_dict()             # plain dict for your own pipeline

# Each analyzer is available on its own, too:
from nlp_insights import analyze_sentiment, extract_keywords, analyze_readability

print(analyze_sentiment("I love this!").label)        # -> "positive"
print([k.term for k in extract_keywords(text)[:5]])
print(analyze_readability(text).flesch_reading_ease)
```

---

## Testing

```bash
make test          # run the suite
make cov           # run with a coverage report
# or directly:
python -m pytest
python -m pytest --cov=nlp_insights --cov-report=term-missing
```

Expected result: **69 passed**, ~96% line coverage. Every analyzer is covered
by focused tests on fixed inputs, plus end-to-end CLI tests.

---

## Project structure

```
nlp-text-insights/
├── src/nlp_insights/
│   ├── __init__.py        # public API re-exports
│   ├── tokenizer.py       # normalization, tokenization, sentence splitting
│   ├── stopwords.py       # curated stop-word list
│   ├── corpus.py          # bundled synthetic labeled sentiment corpus
│   ├── sentiment.py       # from-scratch Naive Bayes classifier
│   ├── keywords.py        # TF-IDF keyword extraction
│   ├── summarizer.py      # extractive summarization
│   ├── readability.py     # syllables + Flesch metrics
│   ├── entities.py        # regex entity extraction
│   ├── analyzer.py        # orchestrates the full pipeline
│   ├── report.py          # text / JSON report rendering
│   └── cli.py             # argparse command-line interface
├── tests/                 # pytest suite (one module per analyzer + CLI)
├── samples/review.txt     # example document
├── pyproject.toml         # packaging + pytest config
├── Makefile               # install / test / cov / demo shortcuts
├── LICENSE                # MIT
└── README.md
```

---

## How it works (a peek under the hood)

- **Sentiment.** Text is tokenized and passed through a negation transform that
  prefixes tokens after a negator with `not_` until a clause boundary. A
  Multinomial Naive Bayes model with Laplace smoothing scores each class; a
  numerically-stable softmax turns log-scores into calibrated probabilities and
  a signed polarity in `[-1, 1]`.
- **Keywords & summary.** Each sentence is treated as a mini-document. TF-IDF
  weights surface terms that are locally frequent but globally rare; the
  summarizer reuses those weights to score whole sentences, adds a small bonus
  for opening sentences, and returns the top ones **in their original order**.
- **Readability.** A vowel-group syllable heuristic (with silent-`e` and `-le`
  corrections) feeds the standard Flesch Reading Ease and Flesch-Kincaid Grade
  formulas.

### Known limitations & real-world adapters

- The bundled corpus is intentionally small and synthetic — great for
  reproducible demos and unit tests. Swap in your own `(text, label)` data via
  `NaiveBayesSentiment().fit(...)` to specialize the model for your domain.
- Regex entity extraction favors precision on common formats; sentence-initial
  capitalized words can occasionally be flagged as proper nouns. For heavier NER
  needs, the `entities` module is a clean seam to plug a statistical tagger
  behind the same `Entity` interface.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 mooceanstudio.
