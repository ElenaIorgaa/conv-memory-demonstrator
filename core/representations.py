"""
The four memory representations compared in the paper.

Every memory item is a dict:
    {"conv": <conversation id>, "uids": [<turn uids it covers>], "text": <embedded text>}

  turns     - one item per dialogue turn (baseline)
  segments  - sliding window of W turns with stride S inside one session
  facts     - atomic facts extracted by an LLM from one turn
  summaries - one LLM/seq2seq summary per session
"""
import json
import re

from config import SEGMENT_STRIDE, SEGMENT_WINDOW

REPRESENTATIONS = ["turns", "segments", "facts", "summaries"]


def build_turns(conversations):
    return [{"conv": t.conv, "uids": [t.uid], "text": t.line}
            for c in conversations for t in c.turns]


def build_segments(conversations, window=SEGMENT_WINDOW, stride=SEGMENT_STRIDE):
    items = []
    for c in conversations:
        for s in c.sessions:
            for start in range(0, len(s.turns), stride):
                w = s.turns[start:start + window]
                if len(w) < 2:          # same rule as the paper's step2_representations.py
                    continue
                items.append({"conv": c.id, "uids": [t.uid for t in w],
                              "text": "\n".join(t.line for t in w)})
    return items


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_facts(path):
    return [{"conv": r["conv"], "uids": [r["uid"]], "text": r["text"]} for r in load_jsonl(path)]


def load_summaries(path):
    return [{"conv": r["conv"], "uids": r["uids"], "text": r["text"], "session": r["session"]}
            for r in load_jsonl(path)]


def parse_facts(llm_output: str) -> list[str]:
    """Same parsing as the paper: numbered/bulleted lines longer than 10 chars."""
    if "NO FACTS" in llm_output.upper() or len(llm_output.strip()) < 10:
        return []
    facts = []
    for line in llm_output.strip().split("\n"):
        fact = re.sub(r"^[\d]+[.)]\s*", "", line).strip()
        fact = re.sub(r"^[-•*]\s*", "", fact).strip()
        if len(fact) > 10:
            facts.append(fact)
    return facts
