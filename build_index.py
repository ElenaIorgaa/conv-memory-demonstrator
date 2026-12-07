"""
Builds the retrieval index used by the demonstrator.

For each of the six embedding models it embeds the four memory representations
(turns, W=5/S=3 segments, facts, session summaries) and the 695 benchmark
questions, L2-normalises them and stores them as float16 in index/<model>.npz.
Item texts and turn ids go to index/items.json.

    python build_index.py                 # all six models
    python build_index.py --models bge-m3 bert-base
    python build_index.py --force         # rebuild even if up to date

Re-running skips models whose index already matches the current items.
"""
import argparse
import gc
import hashlib
import json
import time

import numpy as np

from config import (EMBEDDING_MODELS, FACTS_FILE, FACTS_LLM_LABEL, INDEX_DIR, SEGMENT_STRIDE,
                    SEGMENT_WINDOW, SUMMARIES_FILE, SUMMARY_MODEL)
from core.locomo import load_locomo
from core.retrieval import best_device, l2_normalise
from core.representations import REPRESENTATIONS, build_segments, build_turns, load_facts, load_summaries


def normalise(x):
    """L2-normalised float16 (halves the index size; cosine scores change by < 1e-3)."""
    return l2_normalise(x).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(EMBEDDING_MODELS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    INDEX_DIR.mkdir(exist_ok=True)
    conversations, questions = load_locomo()
    if not SUMMARIES_FILE.exists():
        raise SystemExit(f"{SUMMARIES_FILE.name} missing: run scripts/build_summaries.py first")

    items = {
        "turns": build_turns(conversations),
        "segments": build_segments(conversations),
        "facts": load_facts(FACTS_FILE),
        "summaries": load_summaries(SUMMARIES_FILE),
    }
    meta = {
        "segment_window": SEGMENT_WINDOW, "segment_stride": SEGMENT_STRIDE,
        "facts_llm": FACTS_LLM_LABEL, "summary_model": SUMMARY_MODEL,
        "counts": {r: len(items[r]) for r in REPRESENTATIONS} | {"questions": len(questions)},
    }
    digest = hashlib.sha1(json.dumps([[i["text"] for i in items[r]] for r in REPRESENTATIONS]
                                     + [q.question for q in questions]).encode()).hexdigest()
    meta["digest"] = digest
    with open(INDEX_DIR / "items.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": items}, f, ensure_ascii=False)
    print("Items:", meta["counts"])

    from sentence_transformers import SentenceTransformer
    dev = best_device()
    for name in args.models:
        cfg = EMBEDDING_MODELS[name]
        path = INDEX_DIR / f"{name}.npz"
        if path.exists() and not args.force:
            with np.load(path) as z:
                if str(z["digest"]) == digest:
                    print(f"[{name}] up to date - skip")
                    continue
        t0 = time.time()
        print(f"[{name}] loading {cfg['path']} on {dev}")
        model = SentenceTransformer(cfg["path"], device=dev)
        arrays = {}
        for rep in REPRESENTATIONS:
            texts = [i["text"] for i in items[rep]]
            arrays[rep] = normalise(model.encode(texts, batch_size=64, convert_to_numpy=True,
                                                 show_progress_bar=len(texts) > 5000))
            print(f"[{name}] {rep}: {arrays[rep].shape}")
        arrays["questions"] = normalise(model.encode([q.question for q in questions], batch_size=64,
                                                     convert_to_numpy=True))
        np.savez(path, digest=np.array(digest), **arrays)
        print(f"[{name}] saved {path.name} ({time.time() - t0:.0f}s)")
        del model, arrays
        gc.collect()


if __name__ == "__main__":
    main()
