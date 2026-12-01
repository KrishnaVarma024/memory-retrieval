"""LongMemEval_S (Wu et al., ICLR 2025), for past-chat retrieval.

500 questions, each over its own chat history of about 50 sessions (about
115k tokens). The sessions that hold the answer are labelled, and within them
the turns. Here only the retrieval half is measured, no answer generation:
given the question, do the right sessions (and turns) come back near the top?
That's the half this project builds; reading the retrieved turns and answering
is the job of whatever model uses the memory.

Each question is its own collection, as in the paper: one history, searched
for one question. Turns are the retrieval unit (both roles), and a session
ranks where its best turn does. The 30 abstention questions (ids ending in
_abs) ask about things never said, so they have no right sessions and are left
out of retrieval metrics.

The file comes from the cleaned release on the Hugging Face Hub at a fixed
commit, checked against its SHA-256.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .bm25 import BM25, InvertedIndex
from .datasets import sha256_of
from .dense import ExactIndex
from .hybrid import SHIPPED, FusionConfig, HybridSearcher, top_depth
from .text import DEFAULT, Analyzer

URL = ("https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
       "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json")
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
DEFAULT_PATH = Path("data/longmemeval/longmemeval_s_cleaned.json")


@dataclass(frozen=True)
class ChatTurn:
    role: str
    text: str
    has_answer: bool


@dataclass(frozen=True)
class Session:
    id: str
    date: str  # "YYYY-MM-DDTHH:MM:00Z"
    turns: tuple[ChatTurn, ...]


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    date: str
    answer_sessions: frozenset[str]
    sessions: tuple[Session, ...]

    @property
    def abstention(self) -> bool:
        return self.id.endswith("_abs")


def download(path: Path = DEFAULT_PATH) -> Path:
    """Fetch the file if it's missing or corrupt, checking its SHA-256 before it gets its real name."""
    if path.exists() and sha256_of(path) == SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256_of(tmp) != SHA256:
            raise ValueError(f"{path.name}: SHA-256 mismatch")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def parse_date(text: str) -> str:
    """'2023/05/20 (Sat) 02:21' as '2023-05-20T02:21:00Z'."""
    t = time.strptime(text.split(" (")[0] + " " + text.split(") ")[1], "%Y/%m/%d %H:%M")
    return time.strftime("%Y-%m-%dT%H:%M:00Z", t)


def load(path: Path = DEFAULT_PATH) -> list[Question]:
    out = []
    for q in json.loads(Path(path).read_text()):
        sessions = tuple(
            Session(sid, parse_date(date), tuple(ChatTurn(t["role"], t["content"], bool(t.get("has_answer"))) for t in turns))
            for sid, date, turns in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]))
        out.append(Question(q["question_id"], q["question_type"], q["question"], parse_date(q["question_date"]),
                            frozenset(q["answer_session_ids"]), sessions))
    return out


def sample(questions: Sequence[Question], per_type: int, seed: int = 0) -> list[Question]:
    """`per_type` questions of each type (abstention excluded), chosen with a fixed seed, in file order."""
    by_type = defaultdict(list)
    for i, q in enumerate(questions):
        if not q.abstention:
            by_type[q.type].append(i)
    rng = random.Random(seed)
    chosen = sorted(i for idx in by_type.values() for i in rng.sample(idx, min(per_type, len(idx))))
    return [questions[i] for i in chosen]


@dataclass
class Ranked:
    sessions: list[int]  # session positions, best first (a session ranks at its best turn)
    turns: list[int]  # turn positions, best first


def rank(question: Question, retriever: str, *, analyzer: Analyzer = DEFAULT, k1: float = 0.9, b: float = 0.4,
         vectors: np.ndarray | None = None, query_vector: np.ndarray | None = None,
         config: FusionConfig = SHIPPED, depth: int = 100) -> Ranked:
    """Rank one question's turns with 'bm25', 'dense' or 'hybrid' (Phase 3's shipped fusion)."""
    texts = [t.text for s in question.sessions for t in s.turns]
    session_of = [i for i, s in enumerate(question.sessions) for _ in s.turns]
    if retriever in ("bm25", "hybrid"):
        bm25 = BM25(InvertedIndex([analyzer(t) for t in texts]), k1=k1, b=b)
    if retriever == "bm25":
        order = top_depth(bm25.scores(analyzer(question.question)), depth, positive_only=True)
    elif retriever == "dense":
        order = top_depth((vectors @ np.asarray(query_vector, dtype=np.float32)).astype(np.float32), depth)
    elif retriever == "hybrid":
        order = HybridSearcher(bm25, analyzer, ExactIndex(vectors)).search(question.question, query_vector, config, depth)
    else:
        raise ValueError(f"unknown retriever {retriever!r}")
    turns = [int(i) for i in order]
    sessions = list(dict.fromkeys(session_of[i] for i in turns))
    return Ranked(sessions, turns)


def scores(question: Question, ranked: Ranked) -> dict[str, float]:
    """Session and turn recall (any and all of the right ones), and session nDCG@10, binary relevance."""
    right = {i for i, s in enumerate(question.sessions) if s.id in question.answer_sessions}
    turn_right = {j for j, t in enumerate(t for s in question.sessions for t in s.turns) if t.has_answer}
    out = {}
    for k in (5, 10):
        top = set(ranked.sessions[:k])
        out[f"session_any@{k}"] = float(bool(right & top))
        out[f"session_all@{k}"] = float(right <= top)
    gains = [1.0 if s in right else 0.0 for s in ranked.sessions[:10]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(right), 10)))
    out["session_ndcg@10"] = dcg / ideal if ideal else 0.0
    if turn_right:
        out["turn_any@10"] = float(bool(turn_right & set(ranked.turns[:10])))
    return out


def embed_question(question: Question, encode: Callable[[list[str]], np.ndarray],
                   query_text: Callable[[str], str]) -> tuple[np.ndarray, np.ndarray]:
    """(vectors of every turn, the question's vector)."""
    texts = [t.text for s in question.sessions for t in s.turns]
    return encode(texts), encode([query_text(question.question)])[0]
