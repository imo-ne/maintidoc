"""RAG agentique avec LangChain : le LLM (Qwen via Ollama) choisit ses outils de recherche.

Outils : search_passages, search_tables, search_figures (CLIP + descriptions), read_page.
Chaque résultat d'outil reçoit un identifiant [S#] stable, réutilisé dans la réponse finale.
"""
from __future__ import annotations

import time

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from .indexing import list_manifests, load_manifest
from .models import chat_llm
from .prompts import AGENT_SYSTEM
from .rag import RAGAnswer, Source, answer_question, extract_citations
from .retrieval import Hit, search_figures as _search_figures, search_text

MAX_TOOL_CHARS = 3000   # gestion du contexte : on tronque ce que l'outil renvoie au LLM
MAX_HISTORY_TURNS = 6   # gestion du contexte : nombre de messages d'historique conservés


class SourceRegistry:
    """Attribue des identifiants [S#] stables aux éléments trouvés pendant une exécution."""

    def __init__(self) -> None:
        self.sources: list[Source] = []
        self._by_eid: dict[str, Source] = {}

    def register(self, h: Hit) -> Source:
        if h.element_id in self._by_eid:
            return self._by_eid[h.element_id]
        s = Source(sid=f"S{len(self.sources) + 1}", doc_id=h.doc_id, page=h.page, element_id=h.element_id,
                   element_type=h.element_type, score=h.score, snippet=h.text[:1800], image_path=h.image_path)
        self.sources.append(s)
        self._by_eid[h.element_id] = s
        return s

    def render(self, hits: list[Hit]) -> str:
        if not hits:
            return "Aucun résultat pertinent."
        blocks = []
        for h in hits:
            s = self.register(h)
            kind = {"text": "passage", "table": "tableau", "image": "figure"}.get(h.element_type, h.element_type)
            blocks.append(f"[{s.sid}] ({h.doc_id}, page {h.page}, {kind}, score={h.score:.3f})\n{s.snippet}")
        out = "\n\n".join(blocks)
        return out[:MAX_TOOL_CHARS]


def _default_doc_id(doc_id: str | None) -> str | None:
    if doc_id:
        return doc_id
    docs = sorted(list_manifests(), key=lambda m: m["indexed_at"], reverse=True)
    return docs[0]["doc_id"] if docs else None


def _safe(name: str, fn, registry: "SourceRegistry") -> str:
    """Exécute une recherche ; en cas d'erreur, l'affiche dans le terminal et la renvoie au LLM."""
    try:
        hits = fn()
        print(f"[agent] {name} -> {len(hits)} résultat(s)")
        return registry.render(hits)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        return f"Erreur de l'outil {name} : {type(exc).__name__}: {exc}"


def make_tools(registry: SourceRegistry, doc_id: str | None = None):
    @tool
    def search_passages(query: str) -> str:
        """Recherche sémantique dans le TEXTE des documents indexés (explications, définitions,
        procédures, paramètres cités dans le texte). `query` : requête courte et précise
        (de préférence dans la langue du document)."""
        return _safe("search_passages",
                     lambda: search_text(query, k=3, element_types=["text"], doc_id=doc_id), registry)

    @tool
    def search_tables(query: str) -> str:
        """Recherche dans les TABLEAUX extraits des documents (valeurs chiffrées, scores, comparaisons,
        caractéristiques techniques, codes). Les tableaux sont renvoyés en markdown avec leur légende."""
        return _safe("search_tables",
                     lambda: search_text(query, k=3, element_types=["table"], doc_id=doc_id), registry)

    @tool
    def search_figures(query: str) -> str:
        """Recherche dans les FIGURES / SCHÉMAS / PHOTOS des documents (CLIP + descriptions générées).
        Renvoie la légende et la description textuelle de chaque figure trouvée."""
        return _safe("search_figures", lambda: _search_figures(query, k=3, doc_id=doc_id), registry)

    @tool
    def read_page(page: int) -> str:
        """Lit le texte COMPLET d'une page du document (utile quand un extrait est tronqué
        ou pour obtenir le contexte autour d'un passage). `page` : numéro de page (1 = première)."""
        did = _default_doc_id(doc_id)
        man = load_manifest(did) if did else None
        if not man:
            return "Aucun document indexé."
        text = man["pages"].get(str(page))
        if text is None:
            return f"Page {page} inexistante (le document a {man['stats']['pages']} pages)."
        hit = Hit(text=text, score=1.0, doc_id=did, page=page, element_id=f"{did}:p{page}:page",
                  element_type="text", retriever="page")
        return registry.render([hit])

    return [search_passages, search_tables, search_figures, read_page]


def build_agent(tools):
    llm = chat_llm()
    try:  # LangChain >= 1.0
        from langchain.agents import create_agent

        return create_agent(model=llm, tools=tools, system_prompt=AGENT_SYSTEM)
    except ImportError:  # LangChain 0.3 + LangGraph
        from langgraph.prebuilt import create_react_agent

        return create_react_agent(llm, tools, prompt=AGENT_SYSTEM)


def _text_of(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def run_agent(question: str, history: list[dict] | None = None, doc_id: str | None = None,
              max_tool_calls: int = 6) -> RAGAnswer:
    t0 = time.perf_counter()
    registry = SourceRegistry()
    agent = build_agent(make_tools(registry, doc_id))
    messages = [m for m in (history or []) if m.get("role") in ("user", "assistant")][-MAX_HISTORY_TURNS:]
    messages.append({"role": "user", "content": question})

    try:
        result = agent.invoke({"messages": messages}, config={"recursion_limit": 2 * max_tool_calls + 2})
    except Exception as exc:  # boucle trop longue, modèle sans tool-calling, etc. -> repli RAG direct
        ans = answer_question(question, doc_id=doc_id)
        ans.mode = f"rag (repli agent : {type(exc).__name__})"
        return ans

    steps = []
    for m in result["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            steps += [{"tool": tc["name"], "args": tc["args"]} for tc in m.tool_calls]
    final = _text_of(result["messages"][-1]).strip()

    if not final or not registry.sources:  # l'agent n'a rien cherché -> on force un RAG direct
        ans = answer_question(question, doc_id=doc_id)
        ans.mode = "rag (repli : agent sans recherche)"
        ans.steps = steps
        return ans

    return RAGAnswer(answer=final, sources=registry.sources, cited=extract_citations(final), mode="agent",
                     steps=steps, latency_s=round(time.perf_counter() - t0, 2))
