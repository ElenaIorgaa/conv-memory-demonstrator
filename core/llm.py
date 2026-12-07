"""Minimal Ollama client (stdlib only). Ollama is optional: only stage 3 and on-the-fly
fact extraction need it; everything else runs without it."""
import json
import re
import urllib.request

from config import FACT_PROMPT, OLLAMA_URL, RERANK_PROMPT
from core.representations import parse_facts


def _post(path, payload, timeout):
    req = urllib.request.Request(f"{OLLAMA_URL}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def available_models(timeout=2.0) -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return []


def generate(prompt: str, model: str, timeout=180) -> str:
    out = _post("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                  "options": {"temperature": 0}}, timeout)
    return out["response"].strip()


def relevance_score(question: str, excerpt: str, model: str) -> tuple[int, str]:
    """Stage-3 pointwise relevance score in [1, 10]. Falls back to 5 like the paper."""
    raw = generate(RERANK_PROMPT.format(question=question, excerpt=excerpt[:500]), model)
    m = re.search(r"\d+", raw)
    score = min(max(int(m.group()), 1), 10) if m else 5
    return score, raw


def extract_facts(turn_line: str, model: str) -> list[str]:
    return parse_facts(generate(FACT_PROMPT.format(text=turn_line), model, timeout=300))
