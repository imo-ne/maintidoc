"""Pipeline RAG « direct » : retrieval multimodal -> contexte numéroté -> Qwen (Ollama) -> réponse citée."""
from __future__ import annotations

import re
import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import settings
from .models import chat_llm
from .prompts import ANSWER_SYSTEM, ANSWER_USER, PROMPT_VERSION
from .retrieval import Hit, hybrid_retrieve

MAX_CHARS_PER_SOURCE = 1800


class Source(BaseModel):
    sid: str
    doc_id: str
    page: int
    element_id: str
    element_type: str
    score: float
    snippet: str
    image_path: str | None = None


class RAGAnswer(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    cited: list[str] = Field(default_factory=list, description="Identifiants [S#] réellement cités")
    mode: str = "rag"
    model: str = settings.llm_model
    prompt_version: str = PROMPT_VERSION
    latency_s: float = 0.0
    steps: list[dict] = Field(default_factory=list, description="Appels d'outils (mode agent)")

    @property
    def cited_sources(self) -> list[Source]:
        s = [x for x in self.sources if x.sid in self.cited]
        return s or self.sources


def hits_to_sources(hits: list[Hit], start: int = 1) -> list[Source]:
    return [
        Source(sid=f"S{i}", doc_id=h.doc_id, page=h.page, element_id=h.element_id, element_type=h.element_type,
               score=h.score, snippet=h.text[:MAX_CHARS_PER_SOURCE], image_path=h.image_path)
        for i, h in enumerate(hits, start)
    ]


def format_context(sources: list[Source]) -> str:
    kinds = {"text": "passage", "table": "tableau", "image": "figure"}
    return "\n\n".join(
        f"[{s.sid}] ({s.doc_id}, page {s.page}, {kinds.get(s.element_type, s.element_type)})\n{s.snippet}"
        for s in sources
    )


def extract_citations(text: str) -> list[str]:
    ids = re.findall(r"\bS(\d+)\b", text)
    return sorted({f"S{i}" for i in ids}, key=lambda s: int(s[1:]))


def build_chain():
    prompt = ChatPromptTemplate.from_messages([("system", ANSWER_SYSTEM), ("human", ANSWER_USER)])
    return prompt | chat_llm() | StrOutputParser()


def answer_question(question: str, k: int = 6, doc_id: str | None = None) -> RAGAnswer:
    t0 = time.perf_counter()
    hits = hybrid_retrieve(question, k=k, doc_id=doc_id)
    sources = hits_to_sources(hits)
    if not sources:
        return RAGAnswer(answer="Aucun document indexé ne correspond à la question. Indexez d'abord un PDF.",
                         latency_s=time.perf_counter() - t0)
    text = build_chain().invoke({"context": format_context(sources), "question": question})
    return RAGAnswer(answer=text, sources=sources, cited=extract_citations(text),
                     latency_s=round(time.perf_counter() - t0, 2))
