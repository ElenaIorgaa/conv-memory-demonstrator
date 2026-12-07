"""
Extracts atomic facts from every LoCoMo turn with an Ollama LLM, using the
paper's prompt (config.FACT_PROMPT). Use it to regenerate the facts file from
scratch or with another extractor (e.g. --model llama3.1:8b).

    python scripts/extract_facts.py --model qwen2.5:7b --out data/facts_qwen25_7b.jsonl

It is resumable and takes a few hours for the 5882 turns on a laptop.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import FACT_EXTRACTION_LLM, ROOT  # noqa: E402
from core.llm import extract_facts  # noqa: E402
from core.locomo import load_locomo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=FACT_EXTRACTION_LLM)
    ap.add_argument("--out", default="data/facts_custom.jsonl")
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out

    conversations, _ = load_locomo()
    turns = [t for c in conversations for t in c.turns]
    done = set()
    if out.exists():
        done = {json.loads(line)["uid"] for line in open(out, encoding="utf-8")}
        # the last processed turn may be partial: redo it
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, t in enumerate(turns, 1):
            if t.uid in done:
                continue
            try:
                facts = extract_facts(t.line, args.model)
            except Exception as e:  # keep going, like the paper's script
                print(f"  error at {t.uid}: {e}")
                continue
            for fact in facts:
                f.write(json.dumps({"uid": t.uid, "conv": t.conv, "dia_id": t.dia_id, "text": fact},
                                   ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0:
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(turns)} turns, ~{(len(turns) - i) / rate / 60:.0f} min left")
    print(f"Facts written to {out}. Point config.FACTS_FILE to it and rerun build_index.py.")


if __name__ == "__main__":
    main()
