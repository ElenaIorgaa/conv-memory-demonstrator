"""
Web server of the demonstrator: a JSON API plus the static interface in web/.

    python server.py    # then open http://127.0.0.1:8765
"""
import argparse
import json
import re
import threading
import time
import traceback
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from config import (DEFAULT_MODEL, EMBEDDING_MODELS, FACT_EXTRACTION_LLM, HOST, PORT, QA_CATEGORIES,
                    RERANK_LLM, SEGMENT_STRIDE, SEGMENT_WINDOW, STAGE1_K, STAGE2_K, STAGE3_K, WEB_DIR)
from core import llm
from core.evaluate import evaluate
from core.locomo import Conversation, Session, Turn, load_locomo
from core.representations import build_segments, build_turns
from core.retrieval import METHODS, LocomoStore, MemoryStore, memory_map, metrics, search

CONVERSATIONS, QUESTIONS = load_locomo()
CONV_BY_ID = {c.id: c for c in CONVERSATIONS}
TURN_BY_UID = {t.uid: t for c in CONVERSATIONS for t in c.turns}
STORE = LocomoStore()
CUSTOM = {"store": None, "conv": None, "info": None}   # the user's own dialogue (tab 4)
JOBS = {}


def session_of(uid):
    return int(uid.split("|")[1][1:].split(":")[0])


# ── background jobs (benchmark runs, custom memory) ─────────────────────
def start_job(fn, *args):
    job_id = uuid.uuid4().hex[:10]
    job = JOBS[job_id] = {"status": "running", "progress": 0.0, "message": "", "result": None,
                          "started": time.time()}

    def progress(done, total, message=""):
        job["progress"] = done / max(total, 1)
        if message:
            job["message"] = message

    def run():
        try:
            job["result"] = fn(*args, progress=progress)
            job["status"] = "done"
        except Exception as e:
            traceback.print_exc()
            job["status"], job["message"] = "error", str(e)
        job["progress"] = 1.0

    threading.Thread(target=run, daemon=True).start()
    return job_id


# ── custom dialogue ─────────────────────────────────────────────────────
def parse_dialogue(text):
    """One 'Speaker: text' line per turn. A blank line or a line starting with '#'
    or '---' starts a new session; other lines continue the previous turn."""
    sessions, current = [], []
    for line in (raw.strip() for raw in text.splitlines()):
        if not line or line.startswith(("#", "---")):
            if current:
                sessions.append(current)
                current = []
            continue
        m = re.match(r"^([^:]{1,40}):\s*(.+)$", line)
        if m:
            current.append([m.group(1).strip(), m.group(2).strip()])
        elif current:
            current[-1][1] += " " + line
        else:
            current.append(["Unknown", line])
    if current:
        sessions.append(current)
    if not sessions:
        raise ValueError("No dialogue turns found. Use one 'Speaker: text' line per turn.")
    if sum(len(s) for s in sessions) > 2000:
        raise ValueError("Please keep the dialogue under 2000 turns.")

    conv_sessions = []
    for s_idx, turns in enumerate(sessions, 1):
        session = Session("custom", s_idx, f"session {s_idx}")
        for t_idx, (speaker, text_) in enumerate(turns, 1):
            dia_id = f"D{s_idx}:{t_idx}"
            session.turns.append(Turn(f"custom|{dia_id}", "custom", s_idx, dia_id, speaker, text_))
        conv_sessions.append(session)
    speakers = list(dict.fromkeys(t.speaker for s in conv_sessions for t in s.turns)) + ["", ""]
    return Conversation("custom", (speakers[0], speakers[1]), conv_sessions)


def build_custom(text, model, use_llm, llm_model, progress=None):
    conv = parse_dialogue(text)
    turns = conv.turns
    facts, llm_error = [], None
    if use_llm:
        for i, t in enumerate(turns, 1):
            try:
                facts += [{"conv": "custom", "uids": [t.uid], "text": f}
                          for f in llm.extract_facts(t.line, llm_model)]
            except Exception as e:
                llm_error = f"Fact extraction stopped: {e}"
                break
            progress(i, len(turns) + 1, f"Extracting facts with {llm_model}: turn {i}/{len(turns)}")
    # No summariser runs here, so the custom memory has no summaries.
    items = {"turns": build_turns([conv]), "segments": build_segments([conv]), "facts": facts, "summaries": []}
    store = MemoryStore(items)
    progress(len(turns), len(turns) + 1, f"Embedding with {EMBEDDING_MODELS[model]['label']}")
    store.embeddings(model)
    CUSTOM.update(store=store, conv=conv, info={
        "turns": len(items["turns"]), "segments": len(items["segments"]), "facts": len(facts),
        "sessions": len(conv.sessions), "speakers": list(conv.speakers), "llm_error": llm_error,
        "facts_sample": [f["text"] for f in facts[:12]],
    })
    return CUSTOM["info"]


# ── API ─────────────────────────────────────────────────────────────────
def api_meta(_):
    indexed = STORE.available_models()
    return {
        "models": [{"id": k, "label": v["label"], "dim": v["dim"], "path": v["path"], "indexed": k in indexed}
                   for k, v in EMBEDDING_MODELS.items()],
        "methods": [{"id": k, **v} for k, v in METHODS.items()],
        "conversations": [{"id": c.id, "speakers": c.speakers, "sessions": len(c.sessions), "turns": len(c.turns),
                           "questions": sum(q.conv == c.id for q in QUESTIONS)} for c in CONVERSATIONS],
        "categories": QA_CATEGORIES,
        "index": STORE.meta,
        "params": {"window": SEGMENT_WINDOW, "stride": SEGMENT_STRIDE, "stage1_k": STAGE1_K,
                   "stage2_k": STAGE2_K, "stage3_k": STAGE3_K, "rerank_llm": RERANK_LLM,
                   "fact_llm": FACT_EXTRACTION_LLM},
        "ollama": llm.available_models(),
        "custom": CUSTOM["info"],
    }


def api_questions(query):
    conv = query.get("conv", [""])[0]
    return [{"qid": q.qid, "conv": q.conv, "question": q.question, "answer": q.answer, "category": q.category,
             "evidence": q.evidence} for q in QUESTIONS if conv in ("", q.conv)]


def api_session(query):
    conv_id, s_idx = query["conv"][0], int(query["session"][0])
    conv = CUSTOM["conv"] if conv_id == "custom" else CONV_BY_ID.get(conv_id)
    if conv is None:
        raise ValueError(f"Unknown conversation: {conv_id}")
    session = next((s for s in conv.sessions if s.index == s_idx), None)
    if session is None:
        raise ValueError(f"Unknown session: {s_idx}")
    return {"conv": conv_id, "session": s_idx, "date": session.date,
            "turns": [{"uid": t.uid, "dia_id": t.dia_id, "speaker": t.speaker, "text": t.text}
                      for t in session.turns]}


def api_search(body):
    if body.get("store") == "custom":
        if CUSTOM["store"] is None:
            raise ValueError("Build the custom memory first.")
        store, turns = CUSTOM["store"], {t.uid: t for t in CUSTOM["conv"].turns}
    else:
        store, turns = STORE, TURN_BY_UID

    question = (body.get("question") or "").strip()
    qid = body.get("qid")
    benchmark = QUESTIONS[int(qid)] if qid is not None and store is STORE else None
    if benchmark and question and question != benchmark.question:
        benchmark = None                     # the user edited the text: treat it as a free question
    if benchmark:
        question = benchmark.question
    if not question:
        raise ValueError("Type a question or pick one from the benchmark.")

    start = time.time()
    results = search(store, body.get("model", DEFAULT_MODEL), question, body["method"],
                     scope=body.get("scope") or "all", qid=benchmark.qid if benchmark else None,
                     alpha=float(body.get("alpha", 0.7)), k=int(body.get("k", 10)),
                     llm_model=body.get("llm") or RERANK_LLM)
    out = {"results": results, "ms": round((time.time() - start) * 1000), "question": question}
    if benchmark:
        out["metrics"] = metrics(results, benchmark.evidence)
        out["evidence"] = benchmark.evidence
    for r in results:
        r["dia_ids"] = [u.split("|")[1] for u in r["uids"]]
        r["session"] = session_of(r["uids"][0])
        if r["rep"] == "facts":
            r["source"] = turns[r["uids"][0]].line
    return out


def api_representations(query):
    """The four representations that contain a given turn (tab 5)."""
    uid = query["uid"][0]
    if uid not in TURN_BY_UID:
        raise ValueError(f"Unknown turn: {uid}")
    segments = STORE.items_of_turn("segments", uid)
    # prefer a segment where the turn is in the middle, so it has context on both sides
    segment = next((s for s in segments if 0 < s["uids"].index(uid) < len(s["uids"]) - 1),
                   segments[0] if segments else None)
    summaries = STORE.items_of_turn("summaries", uid)
    return {"turn": TURN_BY_UID[uid].line, "segment": segment["text"] if segment else "",
            "facts": [f["text"] for f in STORE.items_of_turn("facts", uid)],
            "summary": summaries[0]["text"] if summaries else "", "counts": STORE.meta["counts"]}


def api_compare(body):
    """One benchmark question with every indexed model."""
    q = QUESTIONS[int(body["qid"])]
    scope = q.conv if body.get("scope", "conversation") == "conversation" else "all"
    rows = []
    for model in STORE.available_models():
        row = {"model": model, "label": EMBEDDING_MODELS[model]["label"]}
        for method in ("segments", "facts", "two_stage", "hybrid"):
            results = search(STORE, model, q.question, method, scope=scope, qid=q.qid, alpha=0.7)
            m = metrics(results, q.evidence)
            row[method] = {"first_hit": m["first_hit"], "rr": m["rr"],
                           "top": results[0]["text"][:220] if results else ""}
        rows.append(row)
    return {"question": q.question, "answer": q.answer, "category": q.category, "rows": rows}


def api_map(body):
    """Memory map of one benchmark question for every indexed model (tab 2)."""
    q = QUESTIONS[int(body["qid"])]
    scope = q.conv if body.get("scope", "conversation") == "conversation" else "all"
    evidence = set(q.evidence)
    maps = []
    for model in STORE.available_models():
        m = memory_map(STORE, model, q.question, scope=scope, qid=q.qid)
        for p in m["points"]:
            p["evidence"] = bool(evidence.intersection(p.pop("uids")))
        maps.append({"model": model, "label": EMBEDDING_MODELS[model]["label"], **m})
    return {"question": q.question, "maps": maps}


def run_benchmark(body, progress=None):
    questions = [q for q in QUESTIONS if not body.get("conv") or q.conv == body["conv"]]
    if body.get("categories"):
        categories = {int(c) for c in body["categories"]}
        questions = [q for q in questions if q.category in categories]
    # the LLM stage needs one LLM call per candidate, too slow for whole-benchmark runs
    methods = [m for m in body.get("methods", ["segments", "facts"]) if m != "three_stage"]
    models = body.get("models") or [DEFAULT_MODEL]
    out = {"n_questions": len(questions), "runs": []}
    for m_idx, model in enumerate(models):
        label = EMBEDDING_MODELS[model]["label"]

        def model_progress(done, total, m_idx=m_idx, label=label):
            progress(m_idx * total + done, total * len(models), f"{label}: {done}/{total} retrievals")

        run = evaluate(STORE, questions, model, methods, scope_mode=body.get("scope_mode", "all"),
                       alpha=float(body.get("alpha", 0.7)), progress=model_progress)
        run["label"] = label
        out["runs"].append(run)
    return out


def api_evaluate(body):
    return {"job": start_job(run_benchmark, body)}


def api_custom_build(body):
    text = body.get("dialogue", "")
    parse_dialogue(text)                 # report format errors immediately
    use_llm = bool(body.get("extract_facts"))
    llm_model = body.get("llm") or FACT_EXTRACTION_LLM
    if use_llm and llm_model not in llm.available_models():
        raise ValueError(f"Ollama model '{llm_model}' is not available. Is Ollama running?")
    return {"job": start_job(build_custom, text, body.get("model", DEFAULT_MODEL), use_llm, llm_model)}


def api_job(query):
    job = JOBS.get(query["id"][0])
    if job is None:
        raise ValueError("Unknown job.")
    return {k: v for k, v in job.items() if k != "started"} | {"elapsed": round(time.time() - job["started"], 1)}


GET = {"/api/meta": api_meta, "/api/questions": api_questions, "/api/session": api_session,
       "/api/representations": api_representations, "/api/job": api_job}
POST = {"/api/search": api_search, "/api/compare": api_compare, "/api/map": api_map, "/api/evaluate": api_evaluate,
        "/api/custom/build": api_custom_build}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        # the interface is served from disk: always revalidate so an update is picked up at once
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if "/api/job" not in self.path:      # progress polling would flood the log
            super().log_message(fmt, *args)

    def _send_json(self, code, payload):
        body = json.dumps(payload, default=lambda o: o.item() if hasattr(o, "item") else str(o)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _dispatch(self, routes, get_args):
        path = urlparse(self.path).path
        if path not in routes:
            return False
        try:
            self._send_json(200, routes[path](get_args()))
        except (ValueError, KeyError, IndexError) as e:
            self._send_json(400, {"error": str(e) or e.__class__.__name__})
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"error": f"{e.__class__.__name__}: {e}"})
        return True

    def do_GET(self):
        if not self._dispatch(GET, lambda: parse_qs(urlparse(self.path).query)):
            super().do_GET()

    def do_POST(self):
        def body():
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length) or b"{}")
        if not self._dispatch(POST, body):
            self._send_json(404, {"error": "Not found."})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    print(f"Indexed models: {', '.join(STORE.available_models()) or 'none (run build_index.py)'}")
    print(f"Ollama models: {', '.join(llm.available_models()) or 'not running (LLM features disabled)'}")
    print(f"Demonstrator running at http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
