"""
Builds one summary per real LoCoMo session (272 sessions) with BART-large-CNN,
using the generation parameters of the paper (Section III-B):
first 1024 characters, max_length=200, min_length=50, num_beams=4,
length_penalty=2.0, no_repeat_ngram_size=3.

    python scripts/build_summaries.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

from config import SUMMARIES_FILE, SUMMARY_MODEL  # noqa: E402
from core.locomo import load_locomo  # noqa: E402


def main():
    conversations, _ = load_locomo()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(SUMMARY_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARY_MODEL).to(device).eval()

    sessions = [s for c in conversations for s in c.sessions]
    done = {}
    if SUMMARIES_FILE.exists():                      # resumable
        for line in open(SUMMARIES_FILE, encoding="utf-8"):
            r = json.loads(line)
            done[(r["conv"], r["session"])] = r

    t0 = time.time()
    with open(SUMMARIES_FILE, "a", encoding="utf-8") as f:
        for i, s in enumerate(sessions, 1):
            if (s.conv, s.index) in done:
                continue
            dialogue = "\n".join(t.line for t in s.turns)
            inputs = tok(dialogue[:1024], return_tensors="pt", max_length=1024, truncation=True).to(device)
            with torch.no_grad():
                ids = model.generate(inputs["input_ids"], max_length=200, min_length=50, num_beams=4,
                                     length_penalty=2.0, no_repeat_ngram_size=3)
            summary = tok.decode(ids[0], skip_special_tokens=True)
            f.write(json.dumps({"conv": s.conv, "session": s.index, "date": s.date,
                                "uids": [t.uid for t in s.turns], "text": summary}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(sessions)} sessions ({time.time() - t0:.0f}s)")
    print(f"Summaries written to {SUMMARIES_FILE}")


if __name__ == "__main__":
    main()
