# Conversational Memory Retrieval: Demonstrator

Interactive demonstrator for the paper

> **Representation-Embedding Interaction in Conversational Memory Retrieval**
> Elena Iorga, Alexandra-Gabriela Butu, Tiberius Dumitriu
> “Gheorghe Asachi” Technical University of Iași. ICSTCC.

A chat assistant with long-term memory stores past dialogue in a vector database and retrieves it when a new
question arrives. Two design choices decide what comes back: **what is stored** (raw turns, sliding-window
segments, LLM-extracted atomic facts, session summaries) and **which embedding model** turns text into vectors.
The paper shows that the two choices interact: the ranking of representations *reverses* between embedding
models. This demonstrator lets anyone see that on real conversations, question by question, and reproduce the
benchmark numbers.

![Demonstrator](docs/screenshot_ask.png)

## What it shows

| Tab | What you can do | Paper section |
|-----|-----------------|---------------|
| **1 · Ask the memory** | Pick one of the 10 LoCoMo conversations and one of its benchmark questions (or type your own), an embedding model and a pipeline. See the ranked memory items, which ones contain the ground-truth evidence, the score breakdown of every item (dense / fact bonus / segment bonus / LLM / TF-IDF), and the rank of the first hit for every pipeline at once. Open any session transcript with evidence and retrieved turns highlighted. | III, IV-B, IV-E |
| **2 · The ranking reversal** | Run segments vs facts on all 695 questions for the six models and get the Segment/Fact MRR ratio R<sub>e</sub>. Compare all six models on one question and see its *memory map*: the nearest segments and facts placed around the question by cosine similarity, with the evidence outlined. | IV-B, Table 4 |
| **3 · Benchmark runner** | Any combination of models × pipelines × conversations; MRR, Hit@5, Hit@10 and R<sub>e</sub> per question category (Table 8). | IV-C…IV-F |
| **4 · Your own conversation** | Paste any dialogue: it is split into turns and segments, facts are extracted by a local LLM (Ollama), everything is embedded and can be queried with every pipeline. | end-to-end pipeline |
| **5 · How it works & advisor** | Pipeline diagram, the four representations of the same evidence turn, and a *model-aware advisor*: choose the embedding model you must deploy and get the recommended representation, pipeline, TF-IDF weight and whether LLM reranking pays off. | V, VI |

## Methods implemented

All of them follow the configuration described in the paper.

* **Representations**: raw turns (5882), segments with window W=5 / stride S=3 (1958), atomic facts extracted by
  Qwen2.5-7B with the paper's prompt (23 667), BART-large-CNN session summaries (272).
* **Embedding models**: BERT-base (NLI mean tokens), MiniLM-L12 (multilingual paraphrase), GTE-large, BGE-M3,
  E5-large-v2, multilingual-E5-large. Cosine similarity on L2-normalised vectors.
* **2-stage** (Fig. 1): top-20 segments → score + best fact score over the segment's turns → top-10.
* **Reversed 2-stage**: top-20 facts → score + best covering segment score → top-10.
* **3-stage**: 2-stage, then Qwen2.5-14B (Ollama) rates the top-5 from 1 to 10 → s = s₂ + score/10 (eq. 2).
* **Hybrid**: α · minmax(dense) + (1−α) · minmax(TF-IDF), TF-IDF on character 3–5-grams (eq. 3).
* **Metrics**: Hit@K and MRR as in Section III-A; an item covering several turns is a hit if any of them is an
  evidence turn. R<sub>e</sub> = MRR(segments) / MRR(facts) (eq. 1).

## Run it

Requirements: Python ≥ 3.10, ~4 GB of free RAM, ~8 GB of disk for the six Hugging Face models.

```bash
git clone https://github.com/ElenaIorgaa/conv-memory-demonstrator.git
cd conv-memory-demonstrator
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python build_index.py               # once: embeddings for the 6 models (index/, ~330 MB, ~10 min on Apple M-series GPU)
python server.py                    # → http://127.0.0.1:8765
```

`build_index.py --models bge-m3 bert-base` indexes only some models (enough to see the reversal). LoCoMo is
downloaded automatically if `data/locomo10.json` is missing.

**Optional: Ollama** for the LLM stage and for fact extraction from your own dialogues:

```bash
ollama pull qwen2.5:14b   # stage-3 reranker
ollama pull qwen2.5:7b    # fact extractor
```

Without Ollama everything else works; the LLM options are greyed out.

## Repository layout

```
config.py                  models, cutoffs (20/10/5), W/S, prompts
build_index.py             embeds all representations + questions for every model
server.py                  HTTP server + JSON API (standard library only)
core/locomo.py             LoCoMo loader with conversation-aware turn ids
core/representations.py    turns, segments, facts, summaries
core/retrieval.py          single-stage, 2-stage, reversed, 3-stage, hybrid + metrics
core/evaluate.py           batch evaluation (MRR, Hit@K, per category, R_e)
core/llm.py                Ollama client (relevance scoring, fact extraction)
web/                       single-page interface (HTML/CSS/JS, no build step)
data/facts_qwen25_7b.jsonl facts used in the paper, exported from the experiment database
data/summaries_*.jsonl     session summaries
scripts/                   build_summaries, extract_facts (Ollama), export_facts_from_db (pgvector)
```

## Results

Segment/Fact MRR ratio on the 695 questions, shared memory of the 10 conversations (the paper's setting),
computed by the demonstrator (tab 2, ≈3 s on a laptop):

| Model | Segments MRR | Facts MRR | R<sub>e</sub> | Preference |
|---|---|---|---|---|
| BERT-base   | 0.210 | 0.282 | 0.74 | facts |
| MiniLM-L12  | 0.385 | 0.442 | 0.87 | facts |
| GTE-large   | 0.486 | 0.508 | 0.96 | facts |
| BGE-M3      | 0.600 | 0.504 | 1.19 | segments |
| E5-large-v2 | 0.588 | 0.447 | 1.32 | segments |
| mE5-large   | 0.613 | 0.448 | 1.37 | segments |

With one memory per conversation the reversal holds as well (R<sub>e</sub> 0.98 / 0.91 / 0.98 / 1.20 / 1.33 / 1.37),
and the 2-stage pipeline is the best of the dense pipelines for every model in both settings.

## Note on turn identifiers

LoCoMo dialogue ids (`D1:3` = session 1, turn 3) restart in every one of the 10 conversations, so `D1:3` names
ten different turns. The demonstrator gives every turn a global id `conv-26|D1:3`, builds segments and summaries
inside real sessions, and counts a hit only if the retrieved turn belongs to the question's own conversation.
By default each question searches the memory of its own conversation (a per-user memory); the
“all 10 conversations” scope searches one shared memory.

## Data and licences

* LoCoMo: Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL 2024,
  [snap-research/locomo](https://github.com/snap-research/locomo) (CC BY-NC 4.0). The facts and summaries in
  `data/` are derived from it and inherit its licence.
* Embedding models are downloaded from Hugging Face under their own licences.

## Acknowledgment

This research was supported by the project “Romanian Hub for Artificial Intelligence - HRIA”, Smart Growth,
Digitization and Financial Instruments Program, 2021-2027, MySMIS no. 351416.
