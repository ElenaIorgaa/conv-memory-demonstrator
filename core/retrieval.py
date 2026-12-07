"""
Retrieval pipelines evaluated in the paper.

  turns | segments | facts | summaries   single-stage cosine retrieval
  two_stage    top-20 segments, + best fact score of the segment's turns, top-10
  reversed     top-20 facts, + best score of a segment containing the fact's turn, top-10
  three_stage  two_stage, then the top-5 get + LLM relevance / 10
  hybrid       alpha * dense + (1 - alpha) * TF-IDF on segments (min-max normalised)

Each result keeps the components of its score, so the interface can show them.
"""
import json
from collections import OrderedDict
from threading import Lock

import numpy as np

from config import (EMBEDDING_MODELS, INDEX_DIR, MAX_LOADED_MODELS, RERANK_LLM, STAGE1_K, STAGE2_K,
                    STAGE3_K, TFIDF_PARAMS, TOP_K)
from core import llm
from core.representations import REPRESENTATIONS

METHODS = {
    "turns": {"label": "Raw turns"},
    "segments": {"label": "Segments (W=5, S=3)"},
    "facts": {"label": "Atomic facts"},
    "summaries": {"label": "Session summaries"},
    "two_stage": {"label": "2-stage: segments → fact rerank"},
    "reversed": {"label": "Reversed: facts → segment rerank"},
    "three_stage": {"label": "3-stage: 2-stage + LLM rerank", "llm": True},
    "hybrid": {"label": "Hybrid: dense + TF-IDF"},
}


def best_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def l2_normalise(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return x / norms


class Encoders:
    """Keeps the last few sentence-transformer models in memory (needed only for
    questions that are not in the precomputed index)."""

    def __init__(self, capacity=MAX_LOADED_MODELS):
        self.capacity = capacity
        self.models = OrderedDict()
        self.lock = Lock()

    def encode(self, model_name, texts):
        with self.lock:
            if model_name not in self.models:
                from sentence_transformers import SentenceTransformer
                while len(self.models) >= self.capacity:
                    self.models.popitem(last=False)
                self.models[model_name] = SentenceTransformer(EMBEDDING_MODELS[model_name]["path"],
                                                              device=best_device())
            self.models.move_to_end(model_name)
            x = self.models[model_name].encode(texts, batch_size=64, convert_to_numpy=True)
        return l2_normalise(x.astype(np.float32))


ENCODERS = Encoders()


class MemoryStore:
    """Memory items of the four representations and their embeddings per model.
    Embeddings are computed on first use (used for the custom dialogue)."""

    def __init__(self, items):
        self.items = items
        self.conv = {r: np.array([i["conv"] for i in items[r]]) for r in REPRESENTATIONS}
        self.lock = Lock()
        self._emb = {}
        self._sub = {}
        self._tfidf = None

    def embeddings(self, model):
        with self.lock:
            if model not in self._emb:
                self._emb[model] = self._load_embeddings(model)
            return self._emb[model]

    def _load_embeddings(self, model):
        dim = EMBEDDING_MODELS[model]["dim"]
        return {r: ENCODERS.encode(model, [i["text"] for i in self.items[r]]) if self.items[r]
                else np.zeros((0, dim), np.float32) for r in REPRESENTATIONS}

    def query_vector(self, model, question, qid=None):
        return ENCODERS.encode(model, [question])[0]

    def items_of_turn(self, rep, uid):
        return [it for it in self.items[rep] if uid in it["uids"]]

    def subset(self, model, rep, scope):
        """Indices and embedding rows of `rep` inside the scope (a conversation id or 'all')."""
        key = (model, rep, scope)
        if key not in self._sub:
            full = self.embeddings(model)[rep]
            if scope == "all":
                self._sub[key] = (np.arange(len(full)), full)
            else:
                idx = np.nonzero(self.conv[rep] == scope)[0]
                self._sub[key] = (idx, full[idx])
        return self._sub[key]

    def tfidf(self):
        """TF-IDF fitted on all segment texts (character 3-5-grams)."""
        with self.lock:
            if self._tfidf is None:
                from sklearn.feature_extraction.text import TfidfVectorizer
                vec = TfidfVectorizer(**TFIDF_PARAMS)
                self._tfidf = (vec, vec.fit_transform([i["text"] for i in self.items["segments"]]))
            return self._tfidf


class LocomoStore(MemoryStore):
    """LoCoMo memory with the embeddings precomputed by build_index.py."""

    def __init__(self):
        path = INDEX_DIR / "items.json"
        if not path.exists():
            raise SystemExit("index/items.json not found: run `python build_index.py` first.")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        super().__init__(data["items"])
        self.meta = data["meta"]
        self._questions = {}

    def available_models(self):
        return [m for m in EMBEDDING_MODELS if (INDEX_DIR / f"{m}.npz").exists()]

    def _load_embeddings(self, model):
        path = INDEX_DIR / f"{model}.npz"
        if not path.exists():
            raise ValueError(f"No index for {model}: run `python build_index.py --models {model}`")
        with np.load(path) as z:
            self._questions[model] = z["questions"].astype(np.float32)
            return {r: z[r].astype(np.float32) for r in REPRESENTATIONS}

    def query_vector(self, model, question, qid=None):
        if qid is None:
            return super().query_vector(model, question)
        self.embeddings(model)
        return self._questions[model][qid]


def _top(scores, k):
    k = min(k, len(scores))
    if k == 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def _minmax(x):
    if len(x) == 0 or x.max() == x.min():
        return np.zeros_like(x)
    return (x - x.min()) / (x.max() - x.min())


def _result(store, rep, idx, score, **parts):
    item = store.items[rep][idx]
    parts = {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in parts.items()}
    return {"rep": rep, "index": int(idx), "text": item["text"], "uids": item["uids"],
            "conv": item["conv"], "score": float(score), "parts": parts}


def _best_per_turn(store, rep, idx, scores):
    """For every turn uid: (best score, item index) among the given items of `rep`."""
    best = {}
    for i, s in zip(idx, scores):
        for uid in store.items[rep][i]["uids"]:
            if uid not in best or s > best[uid][0]:
                best[uid] = (float(s), int(i))
    return best


def search(store, model, question, method, scope="all", qid=None, alpha=0.7, k=TOP_K,
           llm_model=RERANK_LLM):
    """Runs one retrieval method; scope is a conversation id or 'all'."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    q = store.query_vector(model, question, qid)

    if method in REPRESENTATIONS:
        idx, emb = store.subset(model, method, scope)
        s = emb @ q
        return [_result(store, method, idx[i], s[i], semantic=s[i]) for i in _top(s, k)]
    if method == "two_stage":
        return _two_stage(store, model, q, scope)[:k]
    if method == "three_stage":
        return _three_stage(_two_stage(store, model, q, scope), question, llm_model)[:k]
    if method == "reversed":
        return _reversed(store, model, q, scope)[:k]
    return _hybrid(store, model, q, question, scope, alpha, k)


def _two_stage(store, model, q, scope):
    seg_idx, seg_emb = store.subset(model, "segments", scope)
    fact_idx, fact_emb = store.subset(model, "facts", scope)
    seg_scores = seg_emb @ q
    best_fact = _best_per_turn(store, "facts", fact_idx, fact_emb @ q)

    ranked = []
    for stage1_rank, i in enumerate(_top(seg_scores, STAGE1_K), 1):
        seg = seg_idx[i]
        # best fact over the segment's turns; a turn without facts counts as 0
        candidates = [best_fact.get(uid, (0.0, None)) for uid in store.items["segments"][seg]["uids"]]
        fact_score, fact = max(candidates, key=lambda c: c[0])
        ranked.append(_result(store, "segments", seg, seg_scores[i] + fact_score,
                              semantic=seg_scores[i], fact_bonus=fact_score, stage1_rank=stage1_rank,
                              fact_text=store.items["facts"][fact]["text"] if fact is not None else None))
    ranked.sort(key=lambda r: -r["score"])
    return ranked[:STAGE2_K]


def _reversed(store, model, q, scope):
    fact_idx, fact_emb = store.subset(model, "facts", scope)
    seg_idx, seg_emb = store.subset(model, "segments", scope)
    fact_scores = fact_emb @ q
    best_seg = _best_per_turn(store, "segments", seg_idx, seg_emb @ q)

    ranked = []
    for stage1_rank, i in enumerate(_top(fact_scores, STAGE1_K), 1):
        fact = fact_idx[i]
        seg_score = best_seg.get(store.items["facts"][fact]["uids"][0], (0.0, None))[0]
        ranked.append(_result(store, "facts", fact, fact_scores[i] + seg_score,
                              semantic=fact_scores[i], segment_bonus=seg_score, stage1_rank=stage1_rank))
    ranked.sort(key=lambda r: -r["score"])
    return ranked[:STAGE2_K]


def _three_stage(ranked, question, llm_model):
    """Adds LLM relevance / 10 to the top-5 of stage 2. Since the bonus is positive,
    ranks 6-10 stay below them in their stage-2 order."""
    head, tail = ranked[:STAGE3_K], ranked[STAGE3_K:]
    for r in head:
        try:
            score, raw = llm.relevance_score(question, r["text"], llm_model)
            r["parts"]["llm_raw"] = raw[:20]
        except Exception as e:
            score = 5  # neutral score when the LLM is unavailable
            r["parts"]["llm_error"] = str(e)[:120]
        r["parts"]["stage2_score"] = r["score"]
        r["parts"]["llm_score"] = score
        r["score"] += score / 10
    head.sort(key=lambda r: -r["score"])
    return head + tail


def _hybrid(store, model, q, question, scope, alpha, k):
    idx, emb = store.subset(model, "segments", scope)
    dense = emb @ q
    vec, matrix = store.tfidf()
    # TF-IDF rows are L2-normalised, so the dot product is the cosine similarity
    sparse = (matrix[idx] @ vec.transform([question]).T).toarray().ravel()
    dense_n, sparse_n = _minmax(dense), _minmax(sparse)
    final = alpha * dense_n + (1 - alpha) * sparse_n
    return [_result(store, "segments", idx[i], final[i], semantic=dense[i], semantic_norm=dense_n[i],
                    tfidf=sparse[i], tfidf_norm=sparse_n[i], alpha=alpha) for i in _top(final, k)]


def memory_map(store, model, question, scope="all", qid=None, n=25):
    """Polar map of the nearest segments and facts around the question.

    The radius encodes the cosine similarity to the question (rings are labelled with it),
    the angle comes from the first two principal components of the plotted items, so items
    that are similar to each other land in the same direction."""
    q = store.query_vector(model, question, qid)
    picked, vecs = [], []
    for rep in ("segments", "facts"):
        idx, emb = store.subset(model, rep, scope)
        s = emb @ q
        for rank, i in enumerate(_top(s, n), 1):
            picked.append((rep, int(idx[i]), float(s[i]), rank))
            vecs.append(emb[i].astype(np.float32))
    if not picked:
        return {"points": [], "cos_max": 0.0, "cos_min": 0.0}
    x = np.stack(vecs)
    x = x - x.mean(axis=0)
    u, sv, _ = np.linalg.svd(x, full_matrices=False)
    pc = u[:, :2] * sv[:2]
    angle = np.arctan2(pc[:, 1], pc[:, 0])
    cos = np.array([p[2] for p in picked])
    hi, lo = float(cos.max()), float(cos.min())
    radius = 0.12 + 0.88 * (hi - cos) / (hi - lo if hi > lo else 1.0)
    points = []
    for (rep, i, c, rank), a, r in zip(picked, angle, radius):
        item = store.items[rep][i]
        points.append({"rep": rep, "rank": rank, "cos": c, "uids": item["uids"], "text": item["text"][:240],
                       "x": float(r * np.cos(a)), "y": float(r * np.sin(a))})
    return {"points": points, "cos_max": hi, "cos_min": lo}


def metrics(results, evidence):
    """Hit@K, reciprocal rank and Recall@5. An item covers the turns it contains and
    is a hit if any of them is an evidence turn."""
    evidence = set(evidence)
    first_hit = next((rank for rank, r in enumerate(results, 1) if evidence & set(r["uids"])), None)
    covered_at_5 = {uid for r in results[:5] for uid in r["uids"]}
    out = {"first_hit": first_hit, "rr": 1 / first_hit if first_hit else 0.0,
           "recall_5": len(evidence & covered_at_5) / len(evidence) if evidence else 0.0}
    for k in (1, 3, 5, 10):
        out[f"hit_{k}"] = int(first_hit is not None and first_hit <= k)
    return out
