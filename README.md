# Information Retrieval System – Assignment 1 (2025-26 S2)
**DSE CLG537**

## Overview
A complete end-to-end Information Retrieval system built with Streamlit.
Covers preprocessing, inverted indexing, phrase query, dictionary search (BST & B-Tree), and tolerant retrieval.

---

## Installation

```bash
pip install streamlit nltk pandas
```

Then download NLTK data (runs automatically on first launch, or manually):

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('omw-1.4')
```

---

## Run

```bash
streamlit run app_v3.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Features

| Tab | Feature | Libraries Used |
|-----|---------|----------------|
| Upload & View | Upload TXT/CSV, build all indexes | `streamlit`, `pandas` |
| Preprocessing | Tokenize → Lowercase → Stop-word removal → Hyphen handling → Stem/Lemmatize | `nltk.tokenize`, `nltk.corpus.stopwords`, `nltk.stem.PorterStemmer`, `nltk.stem.WordNetLemmatizer`, `nltk.pos_tag` |
| Phrase Query | Biword index vs Positional index comparison | Custom Python, `nltk` |
| Dictionary Search | BST vs B-Tree performance benchmark | Custom BST & B-Tree classes, `pandas` |
| Tolerant Retrieval | Wildcard (K-gram), Edit distance (Levenshtein), Phonetic (Soundex) | Custom Python |
| Inferences | Written discussion for all tasks | — |

---

## File Structure

```
app.py          – Main Streamlit application (all code in one file)
requirements.txt
README.md
```

---

## Dataset

- **Built-in:** 15 IR/NLP domain sentences (loaded via "Load Sample Documents" button).
- **Custom:** Upload any `.txt` files or a `.csv` with a `text` column or a `.pdf` files.

---

## Assignment Mapping

| Assignment Task | App Section |
|---|---|
| A – Streamlit workflow | All tabs |
| B – Text Preprocessing | Tab: Preprocessing |
| B – Stemming vs Lemmatization | Tab: Preprocessing → Comparison table |
| C – Biword & Positional Index | Tab: Phrase Query |
| D – BST & B-Tree | Tab: Dictionary Search |
| E – Tolerant Retrieval | Tab: Tolerant Retrieval |
| G – Inferences | Tab: Inferences |
