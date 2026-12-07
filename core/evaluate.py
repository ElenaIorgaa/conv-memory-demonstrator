"""Benchmark evaluation: MRR, Hit@K and the Segment/Fact ratio R_e, overall and per question category."""
import time

import numpy as np

from config import QA_CATEGORIES
from core.retrieval import metrics, search

KEYS = ("rr", "hit_1", "hit_3", "hit_5", "hit_10", "recall_5")


def evaluate(store, questions, model, methods, scope_mode="all", alpha=0.7, progress=None):
    """scope_mode 'all': one memory shared by all conversations (the paper's setting);
    'conversation': each question searches only the memory of its own conversation."""
    start = time.time()
    rows = {m: [] for m in methods}
    total, done = len(questions) * len(methods), 0
    for q in questions:
        scope = q.conv if scope_mode == "conversation" else "all"
        for m in methods:
            row = metrics(search(store, model, q.question, m, scope=scope, qid=q.qid, alpha=alpha), q.evidence)
            row["category"] = q.category
            rows[m].append(row)
            done += 1
            if progress and done % 50 == 0:
                progress(done, total)

    summary = {}
    for m, rs in rows.items():
        if not rs:
            continue
        agg = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}
        agg["mrr"] = agg.pop("rr")
        agg["n"] = len(rs)
        agg["by_category"] = {}
        for c, name in QA_CATEGORIES.items():
            rr = [r["rr"] for r in rs if r["category"] == c]
            if rr:
                agg["by_category"][str(c)] = {"name": name, "mrr": float(np.mean(rr)), "n": len(rr)}
        summary[m] = agg

    out = {"model": model, "scope_mode": scope_mode, "methods": summary, "seconds": round(time.time() - start, 1)}
    if "segments" in summary and "facts" in summary:
        seg, fact = summary["segments"], summary["facts"]
        out["r_e"] = seg["mrr"] / fact["mrr"] if fact["mrr"] else None
        out["r_e_by_category"] = {c: seg["by_category"][c]["mrr"] / fact["by_category"][c]["mrr"]
                                  for c in seg["by_category"]
                                  if fact["by_category"].get(c, {}).get("mrr")}
    return out
