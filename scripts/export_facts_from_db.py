"""
One-time export of the LLM-extracted facts used in the paper from the
PostgreSQL/pgvector experiment database to a portable JSONL file.

The experiment tables store only the LoCoMo dia_id ("D1:3"), which is repeated
across the 10 conversations. Facts were inserted in the same order as the turns
of exp_conversations (which follows LoCoMo order), so walking both lists in
parallel recovers the conversation of every fact.

    python scripts/export_facts_from_db.py --table exp_facts_qwen25_7b \
        --out data/facts_qwen25_7b.jsonl --dbname conversational_db

You only need this if you want to regenerate the shipped facts file; otherwise
use scripts/extract_facts.py to extract facts from scratch with Ollama.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg2  # noqa: E402

from core.locomo import load_locomo, norm_dia_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="exp_facts_qwen25_7b")
    ap.add_argument("--out", default="data/facts_qwen25_7b.jsonl")
    ap.add_argument("--dbname", default="conversational_db")
    ap.add_argument("--user", default=None)
    ap.add_argument("--host", default="localhost")
    args = ap.parse_args()

    conversations, _ = load_locomo()
    turns = [t for c in conversations for t in c.turns]

    conn = psycopg2.connect(dbname=args.dbname, host=args.host, **({"user": args.user} if args.user else {}))
    with conn.cursor() as cur:
        cur.execute("SELECT dia_id, text FROM exp_conversations ORDER BY id")
        db_turns = cur.fetchall()
        cur.execute(f"SELECT source_dia_id, text FROM {args.table} ORDER BY id")
        facts = cur.fetchall()
    conn.close()

    # Sanity check: the database turn order must be the LoCoMo order.
    assert len(db_turns) == len(turns), (len(db_turns), len(turns))
    for (did, text), t in zip(db_turns, turns):
        assert norm_dia_id(did) == t.dia_id and text == t.line, (did, t.uid)

    out, p = [], 0
    for did, text in facts:
        did = norm_dia_id(did)
        while p < len(turns) and turns[p].dia_id != did:
            p += 1
        if p == len(turns):
            sys.exit(f"Could not align fact {did!r}: {text[:60]!r}")
        t = turns[p]
        out.append({"uid": t.uid, "conv": t.conv, "dia_id": t.dia_id, "text": text})

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parents[1] / out_path
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_conv = len({r["conv"] for r in out})
    print(f"Exported {len(out)} facts from {args.table} ({n_conv} conversations) -> {out_path}")


if __name__ == "__main__":
    main()
