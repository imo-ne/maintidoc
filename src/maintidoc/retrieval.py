"""Recherche : texte/tableaux/descriptions (embeddings texte) + images (CLIP), fusion RRF."""
from __future__ import annotations

from pydantic import BaseModel
from llama_index.core.vector_stores.types import VectorStoreQuery

from .models import text_embedder
from .store import build_filters, image_store, text_store
from .vision import embed_text_for_images


class Hit(BaseModel):
    text: str
    score: float
    doc_id: str
    page: int
    element_id: str
    element_type: str  # text | table | image
    retriever: str  # "text" | "clip" | "rrf"
    image_path: str | None = None
    caption: str | None = None

    def label(self) -> str:
        kind = {"text": "passage", "table": "tableau", "image": "figure"}.get(self.element_type, self.element_type)
        return f"{self.doc_id}, page {self.page}, {kind}"


def _to_hits(result, retriever: str) -> list[Hit]:
    hits = []
    sims = result.similarities or [0.0] * len(result.nodes or [])
    for node, sim in zip(result.nodes or [], sims):
        m = node.metadata
        hits.append(
            Hit(
                text=node.get_content(),
                score=float(sim),
                doc_id=m.get("source_doc", "?"),
                page=int(m.get("page", 0)),
                element_id=m.get("element_id", node.node_id),
                element_type=m.get("element_type", "text"),
                retriever=retriever,
                image_path=m.get("image_path"),
                caption=m.get("caption"),
            )
        )
    return hits


def search_text(query: str, k: int = 5, element_types: list[str] | None = None, doc_id: str | None = None) -> list[Hit]:
    """Recherche sémantique dans la table texte (passages, tableaux, descriptions d'images)."""
    q = text_embedder().get_query_embedding(query)
    res = text_store().query(
        VectorStoreQuery(query_embedding=q, similarity_top_k=k, filters=build_filters(doc_id, element_types))
    )
    return _to_hits(res, "text")


def search_images_clip(query: str, k: int = 3, doc_id: str | None = None) -> list[Hit]:
    """Recherche texte -> image dans l'espace CLIP."""
    q = embed_text_for_images(query)
    res = image_store().query(VectorStoreQuery(query_embedding=q, similarity_top_k=k, filters=build_filters(doc_id)))
    return _to_hits(res, "clip")


def rrf_fuse(result_lists: list[list[Hit]], k: int = 60, top_n: int | None = None) -> list[Hit]:
    """Reciprocal Rank Fusion : score = somme 1/(k + rang). Dédoublonne par element_id."""
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for hits in result_lists:
        for rank, h in enumerate(hits, 1):
            scores[h.element_id] = scores.get(h.element_id, 0.0) + 1.0 / (k + rank)
            if h.element_id not in best or h.retriever == "text":
                best[h.element_id] = h
    fused = sorted(best.values(), key=lambda h: scores[h.element_id], reverse=True)
    out = [h.model_copy(update={"score": round(scores[h.element_id], 5), "retriever": "rrf"}) for h in fused]
    return out[:top_n] if top_n else out


def search_figures(query: str, k: int = 3, doc_id: str | None = None) -> list[Hit]:
    """Figures : fusion de la recherche sur les descriptions (texte) et de la recherche CLIP."""
    by_caption = search_text(query, k=k * 2, element_types=["image"], doc_id=doc_id)
    by_clip = search_images_clip(query, k=k * 2, doc_id=doc_id)
    return rrf_fuse([by_caption, by_clip], top_n=k)


def hybrid_retrieve(query: str, k: int = 6, doc_id: str | None = None) -> list[Hit]:
    """Retrieval multimodal utilisé par le RAG direct : texte+tableaux+figures, fusionnés par RRF."""
    textual = search_text(query, k=k + 2, doc_id=doc_id)
    clip = search_images_clip(query, k=2, doc_id=doc_id)
    return rrf_fuse([textual, clip], top_n=k)
