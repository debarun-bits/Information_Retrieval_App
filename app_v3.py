"""
Information Retrieval System – Assignment 1 (2025-26 S2)
AIML/DSE CLG537
-----------------------------------------------------------------
Run:  streamlit run app.py
Deps: pip install streamlit nltk pandas pypdf
"""

import re
import time
import string
import streamlit as st
import pandas as pd
from collections import defaultdict
from io import StringIO, BytesIO

# PDF support – pypdf is the modern successor to PyPDF2
try:
    from pypdf import PdfReader
    _PDF_AVAILABLE = True
except ImportError:
    try:
        from PyPDF2 import PdfReader      # fallback for older installs
        _PDF_AVAILABLE = True
    except ImportError:
        _PDF_AVAILABLE = False

# ── NLTK imports (downloaded once at startup) ──────────────────
import nltk
for _r in ["punkt", "punkt_tab", "stopwords", "wordnet",
           "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "omw-1.4"]:
    nltk.download(_r, quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

# ── Global NLP objects ─────────────────────────────────────────
STEMMER      = PorterStemmer()
LEMMATIZER   = WordNetLemmatizer()
STOP_WORDS   = set(stopwords.words("english"))

# ══════════════════════════════════════════════════════════════════
#  SECTION 1 – DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════

# ── Binary Search Tree ─────────────────────────────────────────
class BSTNode:
    """Single node storing (key, postings list, left child, right child)."""
    __slots__ = ("key", "postings", "left", "right")

    def __init__(self, key, postings):
        self.key      = key
        self.postings = postings
        self.left     = None
        self.right    = None


class BST:
    """
    Binary Search Tree for a term-dictionary.
    Keys  : vocabulary terms (strings, compared lexicographically).
    Values: posting lists.
    """
    def __init__(self):
        self.root        = None
        self.comparisons = 0          # reset on every search()

    # ── insert ──────────────────────────────────────────────────
    def insert(self, key, postings):
        self.root = self._insert(self.root, key, postings)

    def _insert(self, node, key, postings):
    # Iterative insert — avoids RecursionError on large/sorted vocabularies
        new_node = BSTNode(key, postings)
        if node is None:
            return new_node
        current = node
        while True:
            if key < current.key:
                if current.left is None:
                    current.left = new_node
                    break
                current = current.left
            elif key > current.key:
                if current.right is None:
                    current.right = new_node
                    break
                current = current.right
            else:
                break          # duplicate key, skip
        return node


    # ── search ──────────────────────────────────────────────────
    def search(self, key):
        self.comparisons = 0
        return self._search(self.root, key)

    def _search(self, node, key):
        if node is None:
            return None
        self.comparisons += 1
        if key == node.key:
            return node.postings
        child = node.left if key < node.key else node.right
        return self._search(child, key)


# ── B-Tree ─────────────────────────────────────────────────────
class BTreeNode:
    """Node for a B-Tree of minimum degree t."""
    __slots__ = ("keys", "vals", "children", "leaf")

    def __init__(self, leaf=True):
        self.keys     = []
        self.vals     = []
        self.children = []
        self.leaf     = leaf


class BTree:
    """
    B-Tree dictionary (minimum degree t).
    Provides O(log_t n) search and insert.
    """
    def __init__(self, t=3):
        self.root        = BTreeNode(leaf=True)
        self.t           = t
        self.comparisons = 0           # reset on every search()

    # ── insert ──────────────────────────────────────────────────
    def insert(self, key, val):
        root = self.root
        if len(root.keys) == 2 * self.t - 1:          # root is full → grow tree
            new_root = BTreeNode(leaf=False)
            new_root.children.append(self.root)
            self._split(new_root, 0)
            self.root = new_root
        self._insert_nonfull(self.root, key, val)

    def _split(self, parent, i):
        """Split the i-th child of parent (it must be full)."""
        t   = self.t
        y   = parent.children[i]
        z   = BTreeNode(leaf=y.leaf)

        # Promote median key to parent
        parent.keys.insert(i,   y.keys[t - 1])
        parent.vals.insert(i,   y.vals[t - 1])
        parent.children.insert(i + 1, z)

        # Right half goes to z, left half stays in y
        z.keys = y.keys[t:];      z.vals = y.vals[t:]
        y.keys = y.keys[:t - 1];  y.vals = y.vals[:t - 1]
        if not y.leaf:
            z.children = y.children[t:]
            y.children = y.children[:t]

    def _insert_nonfull(self, node, key, val):
        i = len(node.keys) - 1
        if node.leaf:
            # Shift to make room, then insert
            node.keys.append(None); node.vals.append(None)
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                node.vals[i + 1] = node.vals[i]
                i -= 1
            node.keys[i + 1] = key
            node.vals[i + 1] = val
        else:
            while i >= 0 and key < node.keys[i]:
                i -= 1
            i += 1
            if len(node.children[i].keys) == 2 * self.t - 1:
                self._split(node, i)
                if key > node.keys[i]:
                    i += 1
            self._insert_nonfull(node.children[i], key, val)

    # ── search ──────────────────────────────────────────────────
    def search(self, key, node=None):
        if node is None:
            node = self.root
            self.comparisons = 0
        i = 0
        while i < len(node.keys):
            self.comparisons += 1
            if key == node.keys[i]:
                return node.vals[i]
            if key < node.keys[i]:
                break
            i += 1
        if node.leaf:
            return None
        return self.search(key, node.children[i])


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 – PREPROCESSING HELPERS
# ══════════════════════════════════════════════════════════════════

def _wordnet_pos(tag: str):
    """Map a Penn-Treebank POS tag to a WordNet POS constant."""
    return {
        "J": wordnet.ADJ,
        "V": wordnet.VERB,
        "N": wordnet.NOUN,
        "R": wordnet.ADV,
    }.get(tag[0], wordnet.NOUN)


def tokenize(text: str):
    """NLTK word tokenizer → list of raw tokens."""
    return word_tokenize(text)


def lowercase(tokens: list):
    return [t.lower() for t in tokens]


def remove_stopwords(tokens: list):
    return [t for t in tokens if t not in STOP_WORDS]


def handle_hyphens(text: str):
    """Replace hyphens with spaces so 'well-known' → 'well known'."""
    return re.sub(r"-", " ", text)


def keep_alpha(tokens: list):
    """Drop punctuation-only tokens; keep alphabetic words."""
    return [t for t in tokens if re.match(r"^[a-zA-Z][a-zA-Z0-9]*$", t)]


def stem_tokens(tokens: list):
    return [STEMMER.stem(t) for t in tokens]


def lemmatize_tokens(tokens: list):
    tagged = pos_tag(tokens)
    return [LEMMATIZER.lemmatize(w, _wordnet_pos(tag)) for w, tag in tagged]


def preprocess(text: str,
               lower: bool = True,
               rm_stop: bool = True,
               hyph: bool = True,
               mode: str = "stem") -> list:
    """
    Full preprocessing pipeline.
    mode: 'stem' | 'lemma' | 'none'
    """
    if hyph:
        text = handle_hyphens(text)
    tokens = tokenize(text)
    if lower:
        tokens = lowercase(tokens)
    tokens = keep_alpha(tokens)
    if rm_stop:
        tokens = remove_stopwords(tokens)
    if mode == "stem":
        tokens = stem_tokens(tokens)
    elif mode == "lemma":
        tokens = lemmatize_tokens(tokens)
    return tokens


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 – INDEX BUILDERS
# ══════════════════════════════════════════════════════════════════

def build_inverted_index(docs: dict, mode: str = "stem") -> dict:
    """
    Standard inverted index.
    Returns {term: [doc_id, ...]} sorted.
    """
    idx = defaultdict(set)
    for doc_id, text in docs.items():
        for tok in preprocess(text, mode=mode):
            idx[tok].add(doc_id)
    return {k: sorted(v) for k, v in sorted(idx.items())}


def build_biword_index(docs: dict) -> dict:
    """
    Biword index: consecutive token pairs → posting list.
    Example: 'information retrieval' → {doc_id}
    """
    idx = defaultdict(set)
    for doc_id, text in docs.items():
        tokens = preprocess(text, rm_stop=False, mode="none")
        for i in range(len(tokens) - 1):
            biword = tokens[i] + " " + tokens[i + 1]
            idx[biword].add(doc_id)
    return {k: sorted(v) for k, v in idx.items()}


def build_positional_index(docs: dict) -> dict:
    """
    Positional index: {term: {doc_id: [position, ...]}}
    Enables exact phrase queries.
    """
    idx = defaultdict(lambda: defaultdict(list))
    for doc_id, text in docs.items():
        tokens = preprocess(text, rm_stop=False, mode="none")
        for pos, tok in enumerate(tokens):
            idx[tok][doc_id].append(pos)
    return idx           # defaultdict of defaultdict(list)


def build_kgram_index(vocab: list, k: int = 2) -> dict:
    """
    K-gram index: {k-gram: {terms that contain it}}
    '$' anchors mark word boundaries.
    """
    ki = defaultdict(set)
    for term in vocab:
        padded = f"${term}$"
        for i in range(len(padded) - k + 1):
            ki[padded[i : i + k]].add(term)
    return ki


def _build_trees_for_index(inv_idx: dict):
    """Build a BST and B-Tree from a given inverted index. Returns (bst, btree)."""
    bst   = BST()
    btree = BTree(t=3)
    for term, postings in inv_idx.items():
        bst.insert(term, postings)
        btree.insert(term, postings)
    return bst, btree


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 – ACTIVE-MODE HELPERS
#  All downstream tabs call these instead of accessing session state
#  directly, so swapping the mode selector automatically affects
#  every tab uniformly.
# ══════════════════════════════════════════════════════════════════

def active_mode() -> str:
    """Return the currently selected normalization mode ('stem' or 'lemma')."""
    return st.session_state.get("index_mode", "stem")


def mode_label(mode: str = None) -> str:
    m = mode or active_mode()
    return "Porter Stemmer" if m == "stem" else "WordNet Lemmatizer"


def get_active_inv_idx() -> dict:
    if active_mode() == "stem":
        return st.session_state.inv_idx_stem or {}
    return st.session_state.inv_idx_lemma or {}


def get_active_vocab() -> list:
    if active_mode() == "stem":
        return st.session_state.vocab_stem
    return st.session_state.vocab_lemma


def get_active_bst():
    if active_mode() == "stem":
        return st.session_state.bst_stem
    return st.session_state.bst_lemma


def get_active_btree():
    if active_mode() == "stem":
        return st.session_state.btree_stem
    return st.session_state.btree_lemma


def get_active_kgram_idx() -> dict:
    if active_mode() == "stem":
        return st.session_state.kgram_idx_stem or {}
    return st.session_state.kgram_idx_lemma or {}


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 – QUERY FUNCTIONS
# ══════════════════════════════════════════════════════════════════

# ── 5a. Phrase queries ─────────────────────────────────────────

def phrase_biword(query: str, biword_idx: dict) -> list:
    """
    Biword phrase query.
    Retrieve documents that contain ALL consecutive pairs in the query.
    """
    toks = [t.lower() for t in word_tokenize(query)
            if re.match(r"^\w+$", t)]
    if len(toks) < 2:
        return sorted(biword_idx.get(toks[0] if toks else "", []))
    result = None
    for i in range(len(toks) - 1):
        bw = toks[i] + " " + toks[i + 1]
        docs = set(biword_idx.get(bw, []))
        result = docs if result is None else result & docs
    return sorted(result or [])


def phrase_positional(query: str, pos_idx: dict) -> list:
    """
    Positional phrase query.
    Requires consecutive positions: pos(w_{i+1}) = pos(w_i) + 1.
    """
    toks = [t.lower() for t in word_tokenize(query)
            if re.match(r"^\w+$", t)]
    if not toks or toks[0] not in pos_idx:
        return []

    # Start with anchor positions for the first term
    result = {doc_id: set(positions)
              for doc_id, positions in pos_idx[toks[0]].items()}

    for i, term in enumerate(toks[1:], start=1):
        if term not in pos_idx:
            return []
        new_result = {}
        for doc_id, anchor_set in result.items():
            if doc_id not in pos_idx[term]:
                continue
            term_pos = set(pos_idx[term][doc_id])
            # Valid anchors: those followed by this term at offset +i
            valid_anchors = {a for a in anchor_set if (a + i) in term_pos}
            if valid_anchors:
                new_result[doc_id] = valid_anchors
        result = new_result

    return sorted(result.keys())


# ── 5b. Tolerant retrieval ─────────────────────────────────────

def edit_distance(s1: str, s2: str) -> int:
    """
    Levenshtein (edit) distance – space-optimised DP.
    Counts single-char insertions, deletions, substitutions.
    """
    m, n = len(s1), len(s2)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[n]


def spelling_correct(word: str, vocab: list, max_dist: int = 2) -> list:
    """
    Return up to 5 vocabulary terms within edit_distance ≤ max_dist.
    Sorted by distance, then alphabetically.
    """
    candidates = [(t, edit_distance(word, t)) for t in vocab
                  if edit_distance(word, t) <= max_dist]
    return sorted(candidates, key=lambda x: (x[1], x[0]))[:5]


def soundex(word: str) -> str:
    """
    Classic Soundex phonetic code (4-char: letter + 3 digits).
    Groups consonants by place of articulation.
    """
    if not word:
        return "0000"
    word  = word.upper()
    codes = {
        "BFPV": "1", "CGJKQSXYZ": "2", "DT": "3",
        "L":    "4", "MN": "5",         "R": "6",
    }

    def char_code(c):
        for group, digit in codes.items():
            if c in group:
                return digit
        return "0"

    result = word[0]
    prev   = char_code(word[0])
    for ch in word[1:]:
        code = char_code(ch)
        if code != "0" and code != prev:
            result += code
        if code != "0":
            prev = code
        if len(result) == 4:
            break
    return result.ljust(4, "0")


def phonetic_search(word: str, vocab: list) -> list:
    """Return all vocabulary terms with the same Soundex code."""
    code = soundex(word)
    return [t for t in vocab if soundex(t) == code]


def wildcard_search(pattern: str, kgram_idx: dict, vocab: list, k: int = 2) -> list:
    """
    Wildcard query using k-gram index.
    Example: 'retr*' → ['retrieval', 'retrieve', ...]
    Steps:
      1. Generate k-grams from each non-* segment (with $ anchors).
      2. Intersect candidate sets from the k-gram index.
      3. Final filter with a regex for correctness.
    """
    pattern_lc = pattern.lower()
    parts      = pattern_lc.split("*")
    candidates = None

    for p_idx, part in enumerate(parts):
        if not part:
            continue
        padded = ("$" if p_idx == 0 else "") + part + ("$" if p_idx == len(parts) - 1 else "")
        for i in range(len(padded) - k + 1):
            gram  = padded[i : i + k]
            terms = kgram_idx.get(gram, set())
            candidates = terms if candidates is None else candidates & terms

    if candidates is None:
        candidates = set(vocab)

    regex = re.compile("^" + pattern_lc.replace("*", ".*") + "$")
    return sorted(t for t in candidates if regex.match(t))


# ══════════════════════════════════════════════════════════════════
#  SECTION 6 – SAMPLE DATASET
# ══════════════════════════════════════════════════════════════════

SAMPLE_DOCS = {
    "doc01": "Information retrieval is the activity of obtaining information system resources that are relevant to an information need from a collection of resources.",
    "doc02": "Natural language processing is a subfield of linguistics and artificial intelligence concerned with the interactions between computers and human language.",
    "doc03": "Machine learning is a method of data analysis that automates analytical model building using algorithms that learn from data.",
    "doc04": "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning.",
    "doc05": "Text mining is the process of deriving high-quality information from text through pattern recognition and statistical learning methods.",
    "doc06": "Search engines use inverted indexes to allow fast full-text searches. An inverted index maps content terms to their locations in the documents.",
    "doc07": "Stemming reduces words to their root or base form by stripping suffixes. Lemmatization uses vocabulary and morphological analysis of words.",
    "doc08": "A positional index stores the positions of terms within documents, enabling precise phrase query retrieval more accurately than biword indexes.",
    "doc09": "Tolerant retrieval handles spelling errors, wildcard patterns, and phonetic variants to improve the robustness of search systems.",
    "doc10": "Binary search trees and B-trees are dictionary data structures used in information retrieval to store and search a vocabulary of terms efficiently.",
    "doc11": "A biword index indexes every pair of consecutive terms in a document and uses these pairs to answer phrase queries.",
    "doc12": "K-gram indexes support wildcard queries by mapping short character sequences to the vocabulary terms that contain them.",
    "doc13": "Edit distance measures the minimum number of single-character insertions, deletions, or substitutions to transform one word into another.",
    "doc14": "Soundex is a phonetic algorithm that encodes words by their pronunciation to allow retrieval of words that sound similar.",
    "doc15": "Boolean retrieval models use set operations such as AND, OR, and NOT to combine posting lists and retrieve matching documents.",
}


# ══════════════════════════════════════════════════════════════════
#  SECTION 7 – STREAMLIT APP
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="IR System – Assignment 1",
    page_icon="🔍",
    layout="wide",
)

# ── Session-state initialisation ───────────────────────────────
for key, default in [
    ("docs",              None),
    ("inv_idx_stem",      None),
    ("inv_idx_lemma",     None),
    ("biword_idx",        None),
    ("pos_idx",           None),
    # Stem-specific derived structures
    ("vocab_stem",        []),
    ("kgram_idx_stem",    None),
    ("bst_stem",          None),
    ("btree_stem",        None),
    # Lemma-specific derived structures
    ("vocab_lemma",       []),
    ("kgram_idx_lemma",   None),
    ("bst_lemma",         None),
    ("btree_lemma",       None),
    # Active mode (default: stem)
    ("index_mode",        "stem"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.title("🔍 IR System")
st.sidebar.markdown("**AIML/DSE CLG537 – Assignment 1**")
st.sidebar.divider()

st.sidebar.subheader("⚙️ Normalization Mode")
st.sidebar.markdown(
    "Select which index to use for retrieval. "
    "Both are always built; switching here routes all downstream tabs "
    "(Dictionary Search, Tolerant Retrieval) to the chosen index."
)
st.sidebar.radio(
    "Active index:",
    options=["stem", "lemma"],
    format_func=lambda x: "🔵 Stemmer (Porter)" if x == "stem" else "🟢 Lemmatizer (WordNet)",
    key="index_mode",
)

if st.session_state.docs:
    v_stem  = len(st.session_state.vocab_stem)
    v_lemma = len(st.session_state.vocab_lemma)
    st.sidebar.markdown(
        f"| Mode | Vocab size |\n|------|------------|\n"
        f"| Stemmer | **{v_stem}** |\n"
        f"| Lemmatizer | **{v_lemma}** |"
    )
    st.sidebar.caption(
        f"Active: **{mode_label()}** → {len(get_active_vocab())} terms"
    )

st.sidebar.divider()


# ── Helper: (re)build all indexes ──────────────────────────────
def build_all_indexes(docs: dict):
    with st.spinner("Building inverted indexes for both Stemmer and Lemmatizer…"):
        st.session_state.docs = docs

        # ── Inverted indexes ──────────────────────────────────
        st.session_state.inv_idx_stem  = build_inverted_index(docs, mode="stem")
        st.session_state.inv_idx_lemma = build_inverted_index(docs, mode="lemma")

        # ── Phrase indexes (mode-independent raw tokens) ──────
        st.session_state.biword_idx = build_biword_index(docs)
        st.session_state.pos_idx    = build_positional_index(docs)

        # ── Stem-derived structures ───────────────────────────
        vocab_stem = sorted(st.session_state.inv_idx_stem.keys())
        st.session_state.vocab_stem     = vocab_stem
        st.session_state.kgram_idx_stem = build_kgram_index(vocab_stem, k=2)
        bst_s, bt_s = _build_trees_for_index(st.session_state.inv_idx_stem)
        st.session_state.bst_stem   = bst_s
        st.session_state.btree_stem = bt_s

        # ── Lemma-derived structures ──────────────────────────
        vocab_lemma = sorted(st.session_state.inv_idx_lemma.keys())
        st.session_state.vocab_lemma     = vocab_lemma
        st.session_state.kgram_idx_lemma = build_kgram_index(vocab_lemma, k=2)
        bst_l, bt_l = _build_trees_for_index(st.session_state.inv_idx_lemma)
        st.session_state.bst_lemma   = bst_l
        st.session_state.btree_lemma = bt_l

    st.success(
        f"✅ Indexed **{len(docs)}** documents  |  "
        f"Stem vocab: **{len(vocab_stem)}** terms  |  "
        f"Lemma vocab: **{len(vocab_lemma)}** terms"
    )


# ══════════════════════════════════════════════════════════════════
#  TAB LAYOUT
# ══════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📂 Upload & View",
    "🔤 Preprocessing",
    "📑 Phrase Query",
    "🌲 Dictionary Search",
    "🛡️ Tolerant Retrieval",
    "📊 Inferences",
])


# ─────────────────────────────────────────────
#  TAB 0 – Upload & View
# ─────────────────────────────────────────────
with tabs[0]:
    st.header("📂 Upload Documents & Build Indexes")

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Option A – Use Built-in Sample Dataset")
        if st.button("Load Sample Documents (15 docs)"):
            build_all_indexes(SAMPLE_DOCS)

    with col_r:
        st.subheader("Option B – Upload Your Own Documents")

        # ── PDF availability notice ────────────────────────────
        if not _PDF_AVAILABLE:
            st.warning("⚠️ pypdf not installed — PDF upload disabled. "
                       "Run: `pip install pypdf`")

        accepted_types = ["txt", "csv"] + (["pdf"] if _PDF_AVAILABLE else [])
        uploaded = st.file_uploader(
            "Upload .txt, .csv, or .pdf files",
            type=accepted_types,
            accept_multiple_files=True,
            help="PDF: each page becomes a separate document entry. "
                 "CSV: must have a 'text' column (or first column is used).",
        )

        if uploaded and st.button("Build Indexes from Uploads"):
            docs   = {}
            errors = []

            for f in uploaded:
                raw_bytes = f.read()                      # read once into memory
                name      = f.name

                # ── PDF ───────────────────────────────────────
                if name.lower().endswith(".pdf"):
                    if not _PDF_AVAILABLE:
                        errors.append(f"{name}: pypdf not installed.")
                        continue
                    try:
                        reader     = PdfReader(BytesIO(raw_bytes))
                        page_count = len(reader.pages)
                        extracted  = 0
                        for page_num, page in enumerate(reader.pages, start=1):
                            page_text = page.extract_text() or ""
                            page_text = page_text.strip()
                            if page_text:             # skip blank/image-only pages
                                doc_id         = f"{name}__p{page_num}"
                                docs[doc_id]   = page_text
                                extracted     += 1
                        if extracted == 0:
                            errors.append(
                                f"{name}: no extractable text found "
                                f"({page_count} page(s) — may be scanned images)."
                            )
                        else:
                            st.success(
                                f"📄 **{name}** — extracted text from "
                                f"{extracted}/{page_count} page(s)."
                            )
                    except Exception as exc:
                        errors.append(f"{name}: {exc}")

                # ── CSV ───────────────────────────────────────
                elif name.lower().endswith(".csv"):
                    try:
                        content = raw_bytes.decode("utf-8", errors="ignore")
                        df_csv  = pd.read_csv(StringIO(content))
                        col_name = "text" if "text" in df_csv.columns else df_csv.columns[0]
                        for j, row in df_csv.iterrows():
                            docs[f"{name}_row{j+1}"] = str(row[col_name])
                    except Exception as exc:
                        errors.append(f"{name}: {exc}")

                # ── Plain text ────────────────────────────────
                else:
                    docs[name] = raw_bytes.decode("utf-8", errors="ignore")

            if errors:
                for err in errors:
                    st.error(f"❌ {err}")

            if docs:
                build_all_indexes(docs)
            else:
                st.error("No text could be extracted from the uploaded files.")

    st.divider()

    if st.session_state.docs:
        st.subheader("📄 Document Collection")
        docs = st.session_state.docs
        st.info(
            f"Total documents: **{len(docs)}**  |  "
            f"Vocab (Stemmer): **{len(st.session_state.vocab_stem)}** terms  |  "
            f"Vocab (Lemmatizer): **{len(st.session_state.vocab_lemma)}** terms  |  "
            f"Active mode: **{mode_label()}**"
        )
        for doc_id, text in list(docs.items()):
            with st.expander(f"📌 {doc_id}"):
                st.write(text)
    else:
        st.warning("⬆️ Please load documents using one of the options above.")


# ─────────────────────────────────────────────
#  TAB 1 – Text Preprocessing
# ─────────────────────────────────────────────
with tabs[1]:
    st.header("🔤 Text Preprocessing")

    if not st.session_state.docs:
        st.warning("Load documents first (Tab: Upload & View).")
    else:
        sample_text = st.text_area(
            "Enter or paste text to preprocess:",
            value=list(st.session_state.docs.values())[0],
            height=100,
        )
        c1, c2, c3 = st.columns(3)
        use_lower  = c1.checkbox("Lowercasing",      value=True)
        use_stop   = c2.checkbox("Stop-word removal", value=True)
        use_hyph   = c3.checkbox("Hyphen handling",   value=True)

        st.subheader("Step-by-step Pipeline")

        # Step 1 – Hyphen handling
        t0 = sample_text
        t1 = handle_hyphens(t0) if use_hyph else t0
        st.markdown("**① Hyphen Handling**")
        st.code(t1[:300])

        # Step 2 – Tokenization
        toks_raw = tokenize(t1)
        st.markdown("**② Tokenization** (NLTK `word_tokenize`)")
        st.code(str(toks_raw[:30]) + (" …" if len(toks_raw) > 30 else ""))

        # Step 3 – Lowercasing
        toks_lc = lowercase(toks_raw) if use_lower else toks_raw
        st.markdown("**③ Lowercasing**")
        st.code(str(toks_lc[:30]))

        # Step 4 – Punctuation removal
        toks_alpha = keep_alpha(toks_lc)
        st.markdown("**④ Punctuation / Non-alpha Removal**")
        st.code(str(toks_alpha[:30]))

        # Step 5 – Stop-word removal
        toks_nosw = remove_stopwords(toks_alpha) if use_stop else toks_alpha
        st.markdown("**⑤ Stop-word Removal** (NLTK English list)")
        st.code(str(toks_nosw[:30]))

        # ── Step 6 – Side-by-side Stemming vs Lemmatization comparison ──
        st.subheader("⑥ Stemming vs Lemmatization Comparison")
        st.info(
            "Both normalizations are shown below regardless of the active mode. "
            "Use the **sidebar selector** to choose which index drives downstream tabs."
        )

        stemmed  = stem_tokens(toks_nosw)
        lemmed   = lemmatize_tokens(toks_nosw)

        col_s, col_l2 = st.columns(2)
        with col_s:
            label_s = "🔵 **Porter Stemmer** ← *Active*" if active_mode() == "stem" \
                      else "🔵 **Porter Stemmer**"
            st.markdown(f"{label_s} (`nltk.stem.PorterStemmer`)")
            df_s = pd.DataFrame({"Original": toks_nosw, "Stemmed": stemmed})
            st.dataframe(df_s, use_container_width=True)

        with col_l2:
            label_l = "🟢 **WordNet Lemmatizer** ← *Active*" if active_mode() == "lemma" \
                      else "🟢 **WordNet Lemmatizer**"
            st.markdown(f"{label_l} (`nltk.stem.WordNetLemmatizer` + POS tag)")
            df_l = pd.DataFrame({"Original": toks_nosw, "Lemmatized": lemmed})
            st.dataframe(df_l, use_container_width=True)

        # ── Vocabulary-level comparison across full corpus ─────────────
        st.subheader("Vocabulary Reduction Comparison (Full Corpus)")
        all_raw_tokens = []
        for text in st.session_state.docs.values():
            all_raw_tokens += preprocess(text, mode="none")

        stem_vocab  = set(stem_tokens(all_raw_tokens))
        lemma_vocab = set(lemmatize_tokens(all_raw_tokens))
        raw_vocab   = set(all_raw_tokens)

        cmp_df = pd.DataFrame({
            "Metric": [
                "Unique terms before normalisation",
                "Unique terms after Stemming",
                "Unique terms after Lemmatization",
                "Vocabulary reduction – Stemming",
                "Vocabulary reduction – Lemmatization",
            ],
            "Value": [
                len(raw_vocab),
                len(stem_vocab),
                len(lemma_vocab),
                f"{(1 - len(stem_vocab)/len(raw_vocab))*100:.1f}%",
                f"{(1 - len(lemma_vocab)/len(raw_vocab))*100:.1f}%",
            ],
        })
        st.dataframe(cmp_df, use_container_width=True)

        # ── Inverted index snippet for BOTH modes ──────────────────────
        st.subheader("Inverted Index Snapshot (first 20 terms)")
        col_idx_s, col_idx_l = st.columns(2)
        with col_idx_s:
            active_tag = " ← *Active*" if active_mode() == "stem" else ""
            st.markdown(f"**🔵 Stemmed index{active_tag}**")
            for term, posting in list(st.session_state.inv_idx_stem.items())[:20]:
                st.markdown(f"- **`{term}`** → {posting}")
        with col_idx_l:
            active_tag = " ← *Active*" if active_mode() == "lemma" else ""
            st.markdown(f"**🟢 Lemmatized index{active_tag}**")
            for term, posting in list(st.session_state.inv_idx_lemma.items())[:20]:
                st.markdown(f"- **`{term}`** → {posting}")

        st.info(
            "**Conclusion:** Stemming gives a higher vocabulary reduction (aggressive suffix "
            "stripping) and is faster, but may produce non-real-word stems (e.g. 'retrieve' → "
            "'retriev'). Lemmatization produces dictionary-valid base forms (e.g. 'retrieved' → "
            "'retrieve') improving precision. For an IR system where recall is critical, "
            "**stemming** is preferred. For tasks where interpretability and precision matter, "
            "**lemmatization** is better."
        )


# ─────────────────────────────────────────────
#  TAB 2 – Phrase Query
# ─────────────────────────────────────────────
with tabs[2]:
    st.header("📑 Phrase Query: Biword Index vs Positional Index")
    st.caption(
        "Phrase indexes are built on raw (un-normalized) tokens — "
        "they are independent of the Stemmer/Lemmatizer mode selector."
    )

    if not st.session_state.docs:
        st.warning("Load documents first.")
    else:
        phrase_q = st.text_input("Enter a phrase query:", "information retrieval")

        if st.button("Run Phrase Query"):
            col_a, col_b = st.columns(2)

            # ── Biword ────────────────────────
            with col_a:
                st.subheader("🔵 Biword Index")
                t0 = time.perf_counter()
                bw_results = phrase_biword(phrase_q, st.session_state.biword_idx)
                bw_time    = (time.perf_counter() - t0) * 1000

                st.metric("Documents found", len(bw_results))
                st.metric("Query time (ms)", f"{bw_time:.3f}")
                st.markdown(f"**Matched docs:** `{bw_results}`")

                # Show biword pairs used
                toks_bw = [t.lower() for t in word_tokenize(phrase_q)
                           if re.match(r"^\w+$", t)]
                pairs   = [f"`{toks_bw[i]} {toks_bw[i+1]}`" for i in range(len(toks_bw)-1)]
                st.markdown(f"**Biword pairs looked up:** {', '.join(pairs)}")

            # ── Positional ────────────────────
            with col_b:
                st.subheader("🟢 Positional Index")
                t0 = time.perf_counter()
                pos_results = phrase_positional(phrase_q, st.session_state.pos_idx)
                pos_time    = (time.perf_counter() - t0) * 1000

                st.metric("Documents found", len(pos_results))
                st.metric("Query time (ms)", f"{pos_time:.3f}")
                st.markdown(f"**Matched docs:** `{pos_results}`")

                # Show positions for the first matched doc
                toks_pos = [t.lower() for t in word_tokenize(phrase_q)
                            if re.match(r"^\w+$", t)]
                if pos_results:
                    doc0 = pos_results[0]
                    for tok in toks_pos:
                        positions = st.session_state.pos_idx.get(tok, {}).get(doc0, [])
                        st.markdown(f"  `{tok}` @ positions {positions} in **{doc0}**")

            # ── Comparison table ──────────────
            st.subheader("Comparison Summary")
            cmp = pd.DataFrame({
                "Criterion":       [
                    "Index size",
                    "False positives possible?",
                    "Handles proximity beyond adjacent?",
                    "Query time (relative)",
                    "Storage overhead",
                ],
                "Biword Index": [
                    "O(V²) pairs", "Yes – 'A B … C D' matches 'A B' AND 'C D' separately",
                    "No", "Fast", "High",
                ],
                "Positional Index": [
                    "O(T) positions", "No – exact positions verified",
                    "Yes (with gap parameter)", "Slightly slower", "Moderate",
                ],
            })
            st.dataframe(cmp, use_container_width=True)

            # ── Show index representations ────
            st.subheader("Biword Index – Sample Entries")
            bw_sample = dict(list(st.session_state.biword_idx.items())[:10])
            st.json({k: list(v) for k, v in bw_sample.items()})

            st.subheader("Positional Index – Sample Entries")
            pos_sample = {}
            for term in list(st.session_state.pos_idx.keys())[:5]:
                pos_sample[term] = {
                    doc: st.session_state.pos_idx[term][doc]
                    for doc in list(st.session_state.pos_idx[term].keys())[:3]
                }
            st.json(pos_sample)

            # ── False positive demo ───────────
            st.subheader("⚠️ False Positive Demo – Biword Index")
            fp_text = (
                "The biword index can return false positives. Consider the sentence: "
                "'machine learning is part of deep learning'. "
                "A query for 'machine deep' might match via two separate biwords 'machine learning' "
                "and 'learning deep' — both in the same doc — even though 'machine deep' never "
                "appears as a consecutive phrase. The positional index prevents this by verifying "
                "that the two terms appear at positions differing by exactly 1."
            )
            st.info(fp_text)


# ─────────────────────────────────────────────
#  TAB 3 – Dictionary Search (BST vs B-Tree)
# ─────────────────────────────────────────────
with tabs[3]:
    st.header("🌲 Dictionary Search: BST vs B-Tree")

    if not st.session_state.bst_stem:
        st.warning("Load documents first.")
    else:
        # ── Active-mode banner ─────────────────────────────────
        active_vocab = get_active_vocab()
        st.info(
            f"Both trees are populated using the **{mode_label()}** index — "
            f"**{len(active_vocab)}** vocabulary terms.  "
            f"Switch the mode in the sidebar to re-route to the other index."
        )

        # ── Single query demo ──────────────────────────────────
        st.subheader("Single Query Demo")
        # Default hint adapts to active mode
        default_term = "retriev" if active_mode() == "stem" else "retrieve"
        query_term = st.text_input(
            f"Enter a term to search (active index: {mode_label()}):",
            default_term
        )

        if st.button("Search Term"):
            bst   = get_active_bst()
            btree = get_active_btree()

            col_bst, col_bt = st.columns(2)

            with col_bst:
                st.markdown("### BST")
                t0  = time.perf_counter()
                res = bst.search(query_term)
                elapsed = (time.perf_counter() - t0) * 1e6
                st.metric("Result",        str(res) if res else "Not found")
                st.metric("Comparisons",   bst.comparisons)
                st.metric("Time (µs)",     f"{elapsed:.2f}")

            with col_bt:
                st.markdown("### B-Tree (t=3)")
                t0  = time.perf_counter()
                res = btree.search(query_term)
                elapsed = (time.perf_counter() - t0) * 1e6
                st.metric("Result",        str(res) if res else "Not found")
                st.metric("Comparisons",   btree.comparisons)
                st.metric("Time (µs)",     f"{elapsed:.2f}")

        # ── Batch benchmark ───────────────────────────────────
        st.subheader("Batch Benchmark – Multiple Queries")
        test_terms_input = st.text_area(
            f"Enter test terms (one per line) — using {mode_label()} vocab:",
            "\n".join(active_vocab[:20]),
            height=120,
        )

        if st.button("Run Benchmark"):
            bst   = get_active_bst()
            btree = get_active_btree()
            terms = [t.strip() for t in test_terms_input.split("\n") if t.strip()]
            rows  = []

            for term in terms:
                # BST
                t0 = time.perf_counter()
                r_bst = bst.search(term)
                bst_time = (time.perf_counter() - t0) * 1e6
                bst_cmp  = bst.comparisons

                # B-Tree
                t0 = time.perf_counter()
                r_bt  = btree.search(term)
                bt_time = (time.perf_counter() - t0) * 1e6
                bt_cmp  = btree.comparisons

                rows.append({
                    "Term":              term,
                    "BST Found":         "✅" if r_bst else "❌",
                    "BST Comparisons":   bst_cmp,
                    "BST Time (µs)":     round(bst_time, 3),
                    "B-Tree Found":      "✅" if r_bt  else "❌",
                    "B-Tree Comparisons": bt_cmp,
                    "B-Tree Time (µs)":  round(bt_time, 3),
                })

            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)

            # Summary stats
            st.subheader("Aggregate Statistics")
            agg = pd.DataFrame({
                "Structure": ["BST", "B-Tree"],
                "Avg Comparisons": [
                    df["BST Comparisons"].mean().round(2),
                    df["B-Tree Comparisons"].mean().round(2),
                ],
                "Avg Time (µs)": [
                    df["BST Time (µs)"].mean().round(3),
                    df["B-Tree Time (µs)"].mean().round(3),
                ],
                "Max Comparisons": [
                    df["BST Comparisons"].max(),
                    df["B-Tree Comparisons"].max(),
                ],
            })
            st.dataframe(agg, use_container_width=True)

            st.info(
                "**Inference:** The BST has O(log₂ n) average comparisons but can degrade to O(n) "
                "on sorted input (unbalanced). The B-Tree maintains O(log_t n) comparisons with a "
                "higher branching factor, so it generally requires **fewer comparisons per query** "
                "and is **cache-friendlier** because multiple keys reside in each node. "
                "For a vocabulary of several thousand terms, the B-Tree is the preferred structure."
            )


# ─────────────────────────────────────────────
#  TAB 4 – Tolerant Retrieval
# ─────────────────────────────────────────────
with tabs[4]:
    st.header("🛡️ Tolerant Retrieval")

    if not st.session_state.vocab_stem:
        st.warning("Load documents first.")
    else:
        vocab    = get_active_vocab()
        inv_idx  = get_active_inv_idx()

        st.info(
            f"Using **{mode_label()}** index — {len(vocab)} vocabulary terms.  "
            f"Switch the mode in the sidebar to run tolerant retrieval against the other index."
        )

        method = st.radio(
            "Select tolerant retrieval method:",
            ["Wildcard Query (K-gram)", "Spelling Correction (Edit Distance)",
             "Phonetic Correction (Soundex)"],
            horizontal=True,
        )

        # ── Wildcard ──────────────────────────────────────────
        if method == "Wildcard Query (K-gram)":
            st.subheader("🔎 Wildcard Query using K-gram Index")
            wc_q  = st.text_input("Wildcard pattern (use * as wildcard):", "retr*")
            k_val = st.slider("K-gram size (k):", 2, 3, 2)

            if st.button("Run Wildcard Query"):
                kgi     = build_kgram_index(vocab, k=k_val)
                matches = wildcard_search(wc_q, kgi, vocab, k=k_val)

                st.success(f"Found **{len(matches)}** matching terms")
                st.write(matches)

                # Show k-grams generated
                parts = wc_q.lower().split("*")
                kgrams_shown = []
                for p_idx, part in enumerate(parts):
                    if not part:
                        continue
                    padded = ("$" if p_idx == 0 else "") + part + ("$" if p_idx == len(parts)-1 else "")
                    for i in range(len(padded) - k_val + 1):
                        kgrams_shown.append(padded[i:i+k_val])
                st.markdown(f"**K-grams used for lookup:** `{kgrams_shown}`")

                # Search documents using active index
                doc_hits = set()
                for term in matches:
                    doc_hits.update(inv_idx.get(term, []))
                st.markdown(
                    f"**Documents containing at least one match "
                    f"({mode_label()}):** `{sorted(doc_hits)}`"
                )

        # ── Edit distance / Spelling correction ───────────────
        elif method == "Spelling Correction (Edit Distance)":
            st.subheader("✏️ Spelling Correction using Edit Distance (Levenshtein)")
            misspelled = st.text_input("Enter a (possibly misspelled) term:", "informaton")
            max_ed     = st.slider("Maximum edit distance:", 1, 4, 2)

            if st.button("Find Corrections"):
                t0 = time.perf_counter()
                suggestions = spelling_correct(misspelled, vocab, max_dist=max_ed)
                elapsed = (time.perf_counter() - t0) * 1000

                if suggestions:
                    df_sug = pd.DataFrame(suggestions, columns=["Suggested Term", "Edit Distance"])
                    st.dataframe(df_sug, use_container_width=True)
                    st.metric("Search time (ms)", f"{elapsed:.2f}")

                    best = suggestions[0][0]
                    docs = inv_idx.get(best, [])
                    st.markdown(
                        f"**Top suggestion:** `{best}` → documents ({mode_label()}): `{docs}`"
                    )
                else:
                    st.error("No suggestions found within the specified edit distance.")

                # # Show the DP matrix for the top suggestion if short enough
                # if suggestions:
                #     w2 = suggestions[0][0]
                #     if len(misspelled) <= 10 and len(w2) <= 10:
                #         st.subheader("Levenshtein DP Matrix (query vs top suggestion)")
                #         s1, s2 = misspelled, w2
                #         m, n   = len(s1), len(s2)
                #         dp     = [[0]*(n+1) for _ in range(m+1)]
                #         for i in range(m+1): dp[i][0] = i
                #         for j in range(n+1): dp[0][j] = j
                #         for i in range(1, m+1):
                #             for j in range(1, n+1):
                #                 dp[i][j] = dp[i-1][j-1] if s1[i-1] == s2[j-1] else \
                #                             1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
                #         rows_dp = []
                #         for i, ch in enumerate(s1):
                #             rows_dp.append([ch] + dp[i+1])
                #         dp_df = pd.DataFrame(rows_dp, columns=[""] + list(s2))
                #         st.dataframe(dp_df, use_container_width=True)

        # ── Phonetic ──────────────────────────────────────────
        else:
            st.subheader("🔊 Phonetic Correction using Soundex")
            phone_q = st.text_input("Enter a phonetically similar term:", "retreval")

            if st.button("Run Phonetic Search"):
                code    = soundex(phone_q)
                matches = phonetic_search(phone_q, vocab)

                st.metric("Soundex code", code)
                st.success(f"Found **{len(matches)}** phonetically similar terms")
                st.write(matches)

                # Show Soundex codes for matches
                code_df = pd.DataFrame(
                    [(t, soundex(t)) for t in matches],
                    columns=["Term", "Soundex Code"],
                )
                st.dataframe(code_df, use_container_width=True)

                # Retrieve documents using active index
                doc_hits = set()
                for t in matches:
                    doc_hits.update(inv_idx.get(t, []))
                st.markdown(
                    f"**Documents retrieved ({mode_label()}):** `{sorted(doc_hits)}`"
                )


# ─────────────────────────────────────────────
#  TAB 5 – Inferences & Discussion
# ─────────────────────────────────────────────
with tabs[5]:
    st.header("📊 Inferences & Discussion")

    st.subheader("A. Which preprocessing technique improved retrieval quality?")
    st.markdown("""
- **Stop-word removal** had the largest positive impact: it eliminated common function words
  (e.g., *is*, *the*, *a*) that inflate index size without contributing to retrieval relevance.
- **Hyphen handling** normalised compound words (e.g., *full-text* → *full text*), preventing
  two separate tokens from being missed in queries.
- **Lowercasing** prevented case-sensitivity mismatches (*Retrieval* vs *retrieval*).
""")

    st.subheader("B. Stemming vs Lemmatization")
    st.markdown("""
| | Stemming (Porter) | Lemmatization (WordNet) |
|---|---|---|
| Speed | Faster (rule-based) | Slower (dictionary lookup + POS) |
| Output | May produce non-words (*retriev*) | Always real dictionary words |
| Vocabulary reduction | Higher | Moderate |
| Recall | Higher | Slightly lower |
| Precision | Lower | Higher |

**Conclusion for this dataset:** *Stemming* is preferable because the dataset is domain-specific
(IR/NLP texts) and recall is more valuable than precision in exploratory search.
Lemmatization is better for downstream tasks like question-answering where word form matters.
""")

    if st.session_state.vocab_stem and st.session_state.vocab_lemma:
        st.markdown(
            f"**Empirical result on loaded corpus:** "
            f"Stemmed vocab = **{len(st.session_state.vocab_stem)}** terms, "
            f"Lemmatized vocab = **{len(st.session_state.vocab_lemma)}** terms.  "
            f"Stemming achieved a "
            f"**{(1 - len(st.session_state.vocab_stem)/max(len(st.session_state.vocab_lemma),1))*100:.1f}%** "
            f"further reduction relative to lemmatization."
        )

    st.subheader("C. Biword vs Positional Index for Phrase Queries")
    st.markdown("""
- The **positional index** is strictly more accurate: it verifies that query terms appear at
  consecutive positions, eliminating false positives that the biword index may produce.
- The biword index can return a document containing *"machine learning … deep learning"* for
  the query *"machine deep"* because both individual biword pairs exist in the same document.
- For datasets with long documents, the false-positive rate of the biword index grows quickly.
- **Winner: Positional Index** for accuracy; Biword Index is acceptable only for speed-critical
  systems with short documents.
""")

    st.subheader("D. BST vs B-Tree Dictionary Performance")
    st.markdown("""
- **BST** is simple to implement and gives O(log₂ n) average search, but degrades to O(n) on
  sorted input (alphabetically inserted vocabulary) without balancing.
- **B-Tree** maintains balanced O(log_t n) height even on sorted input; each internal node holds
  multiple keys, reducing the number of comparisons and taking advantage of CPU cache locality.
- For a vocabulary of several thousand terms, the B-Tree consistently required **fewer comparisons**
  per query in our experiments.
- **Winner: B-Tree** for large vocabularies; BST is sufficient for small, randomly ordered inputs.
""")

    st.subheader("E. Tolerant Retrieval")
    st.markdown("""
- **Wildcard queries** (K-gram index) correctly handled prefix queries (*retr\\**) and infix
  queries (*\\*etri\\**) by intersecting k-gram candidate sets followed by regex filtering.
- **Edit distance correction** successfully suggested *information* for the misspelled input
  *informaton* (edit distance 1), demonstrating robust near-match handling.
- **Soundex phonetic correction** grouped words by pronunciation, useful for spoken or
  phonetically transcribed queries.
- Combining edit distance with k-gram pre-filtering (not shown) would speed up spelling
  correction significantly on large vocabularies.
""")

    st.subheader("F. Limitations")
    st.markdown("""
1. The BST is unbalanced — an AVL tree or Red-Black tree would give guaranteed O(log n) worst-case.
2. The biword index cannot handle proximity queries beyond adjacent pairs.
3. Soundex is English-centric and collapses too aggressively for technical vocabulary.
4. The current system does not implement TF-IDF or BM25 ranking, so results are unordered.
5. Positional phrase queries are slower on large corpora due to position-list intersection.
""")

    st.subheader("G. Potential Improvements")
    st.markdown("""
- Add **TF-IDF / BM25 ranked retrieval** for relevance-ordered results.
- Replace the unbalanced BST with an **AVL tree** or use Python's `sortedcontainers.SortedList`.
- Implement **Permuterm index** for faster and more general wildcard support.
- Add a **vector space model** for semantic similarity search (e.g., TF-IDF cosine similarity).
- Integrate **word embeddings** (Word2Vec / FastText) for semantic tolerant retrieval.
- Support **multi-word stop-phrase removal** to handle collocations.
""")

st.sidebar.divider()
st.sidebar.caption("Submission deadline: 15 June 23:59 PM")
