"""
Central configuration of the demonstrator.

Every model, cutoff and prompt here mirrors the setup described in the paper
"Representation-Embedding Interaction in Conversational Memory Retrieval"
(ICSTCC, Iorga, Butu, Dumitriu).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
WEB_DIR = ROOT / "web"

LOCOMO_PATH = DATA_DIR / "locomo10.json"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

# ── Embedding models (Table 3 of the paper) ─────────────────────────────
# Ordered by the paper's Segment/Fact MRR ratio R_e (Table 4).
EMBEDDING_MODELS = {
    "bert-base":   {"label": "BERT-base",   "path": "sentence-transformers/bert-base-nli-mean-tokens",             "dim": 768},
    "minilm-l12":  {"label": "MiniLM-L12",  "path": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "dim": 384},
    "gte-large":   {"label": "GTE-large",   "path": "thenlper/gte-large",                                          "dim": 1024},
    "bge-m3":      {"label": "BGE-M3",      "path": "BAAI/bge-m3",                                                 "dim": 1024},
    "e5-large-v2": {"label": "E5-large-v2", "path": "intfloat/e5-large-v2",                                        "dim": 1024},
    "me5-large":   {"label": "mE5-large",   "path": "intfloat/multilingual-e5-large",                              "dim": 1024},
}
DEFAULT_MODEL = "bge-m3"

# How many sentence-transformer models may stay loaded at once (for free-text queries).
MAX_LOADED_MODELS = 2

# ── Memory representations ──────────────────────────────────────────────
SEGMENT_WINDOW = 5   # W  (configuration fixed in the paper)
SEGMENT_STRIDE = 3   # S  -> overlap of W-S = 2 turns

# Facts are extracted once per dialogue turn by an LLM (prompt below).
# The shipped facts file was produced by Qwen2.5-7B, the extractor that gave
# the best fact MRR on 4 of the 6 embedders (Table 6).
FACTS_FILE = DATA_DIR / "facts_qwen25_7b.jsonl"
FACTS_LLM_LABEL = "Qwen2.5-7B"

# Session summaries (one per real LoCoMo session) by the best summariser of Table 7.
SUMMARY_MODEL = "facebook/bart-large-cnn"
SUMMARIES_FILE = DATA_DIR / "summaries_bart_large_cnn.jsonl"

# ── Multi-stage retrieval cutoffs (Section III-E/F) ──────────────────────
STAGE1_K = 20   # candidates retrieved in stage 1
STAGE2_K = 10   # kept after fact reranking (evaluation depth)
STAGE3_K = 5    # re-scored by the LLM in stage 3
TOP_K = 10

# ── Hybrid sparse-dense (Section III-G) ─────────────────────────────────
TFIDF_PARAMS = dict(analyzer="char_wb", ngram_range=(3, 5), max_features=50000, sublinear_tf=True)

# ── LLMs served by Ollama (optional: only stage 3 and on-the-fly fact extraction) ─
OLLAMA_URL = "http://localhost:11434"
RERANK_LLM = "qwen2.5:14b"
FACT_EXTRACTION_LLM = "qwen2.5:7b"

FACT_PROMPT = """Extract ALL factual information from this dialogue turn as a numbered list of atomic facts.
Each fact should be a single, self-contained statement.
Include names, dates, places, opinions, plans, feelings — everything mentioned.
If the turn contains no factual information (just greetings or filler), write "NO FACTS".
Output ONLY the numbered list.

Dialogue turn: {text}

Facts:"""

RERANK_PROMPT = """Rate how relevant this conversation excerpt is to the question.
Score from 1 to 10 (10 = perfectly relevant). Output ONLY the number.

Question: {question}
Excerpt: {excerpt}

Score:"""

# LoCoMo question categories 1-3, named as in Table 8 of the paper.
QA_CATEGORIES = {1: "Cat. 1", 2: "Cat. 2 · Temporal", 3: "Cat. 3"}

HOST = "127.0.0.1"
PORT = 8765
