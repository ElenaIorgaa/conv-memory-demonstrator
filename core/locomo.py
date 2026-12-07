"""
Loading the LoCoMo benchmark.

LoCoMo dialogue ids ("D1:3" = session 1, turn 3) restart in each of the 10
conversations, so the same id names ten different turns. Every turn here gets a
global uid "<sample_id>|D<session>:<turn>" and the evidence of each question is
mapped to uids of its own conversation. Without this, a retrieved item from one
conversation could count as a hit for a question about another.
"""
import json
import re
import urllib.request
from dataclasses import dataclass, field

from config import LOCOMO_PATH, LOCOMO_URL

_DIA_RE = re.compile(r"D\s*:?\s*(\d+)\s*:\s*(\d+)")


def norm_dia_id(raw: str) -> str | None:
    m = _DIA_RE.search(raw or "")
    return f"D{int(m.group(1))}:{int(m.group(2))}" if m else None


def parse_evidence(raw_list) -> list[str]:
    """Evidence entries are sometimes malformed ('D8:6; D9:17', 'D:11:26')."""
    out = []
    for raw in raw_list or []:
        for m in _DIA_RE.finditer(raw):
            did = f"D{int(m.group(1))}:{int(m.group(2))}"
            if did not in out:
                out.append(did)
    return out


def make_uid(conv_id: str, dia_id: str) -> str:
    return f"{conv_id}|{dia_id}"


@dataclass
class Turn:
    uid: str
    conv: str
    session: int
    dia_id: str
    speaker: str
    text: str

    @property
    def line(self) -> str:          # the exact text that is embedded (as in the paper)
        return f"{self.speaker}: {self.text}"


@dataclass
class Session:
    conv: str
    index: int
    date: str
    turns: list[Turn] = field(default_factory=list)


@dataclass
class Conversation:
    id: str
    speakers: tuple[str, str]
    sessions: list[Session]

    @property
    def turns(self) -> list[Turn]:
        return [t for s in self.sessions for t in s.turns]


@dataclass
class Question:
    qid: int
    conv: str
    question: str
    answer: str
    category: int
    evidence: list[str]     # uids


def ensure_locomo():
    if not LOCOMO_PATH.exists():
        LOCOMO_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading LoCoMo from {LOCOMO_URL} ...")
        urllib.request.urlretrieve(LOCOMO_URL, LOCOMO_PATH)


def load_locomo():
    """Returns (conversations, questions) with conversation-aware ids."""
    ensure_locomo()
    with open(LOCOMO_PATH, encoding="utf-8") as f:
        data = json.load(f)

    conversations, questions = [], []
    qid = 0
    for sample in data:
        cid = sample["sample_id"]
        conv = sample["conversation"]
        keys = sorted(
            (k for k in conv if re.fullmatch(r"session_\d+", k)),
            key=lambda k: int(k.split("_")[1]),
        )
        sessions = []
        for k in keys:
            if not conv[k]:
                continue
            idx = int(k.split("_")[1])
            s = Session(cid, idx, conv.get(f"{k}_date_time", ""))
            for t in conv[k]:
                did = norm_dia_id(t["dia_id"])
                s.turns.append(Turn(make_uid(cid, did), cid, idx, did, t["speaker"], t["text"]))
            sessions.append(s)
        conversations.append(Conversation(cid, (conv["speaker_a"], conv["speaker_b"]), sessions))

        # Same filter as the paper: categories 1-3 with evidence -> 695 questions.
        for qa in sample["qa"]:
            if qa.get("category") in (1, 2, 3) and qa.get("evidence"):
                ev = [make_uid(cid, d) for d in parse_evidence(qa["evidence"])]
                answer = qa.get("answer") or qa.get("adversarial_answer") or ""
                questions.append(Question(qid, cid, qa["question"], str(answer), qa["category"], ev))
                qid += 1
    return conversations, questions
