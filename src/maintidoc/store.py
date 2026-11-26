"""Accès à PGVector (PostgreSQL) via LlamaIndex.

Deux tables vectorielles :
- data_<TEXT_TABLE>  : passages texte, tableaux et descriptions d'images (embeddings texte, ex. bge-m3)
- data_<IMAGE_TABLE> : images (embeddings CLIP) -> recherche texte->image
(LlamaIndex préfixe automatiquement les noms de tables par "data_".)
"""
from __future__ import annotations

from functools import lru_cache

from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.postgres import PGVectorStore

from .config import settings

HNSW = {
    "hnsw_m": 16,
    "hnsw_ef_construction": 64,
    "hnsw_ef_search": 40,
    "hnsw_dist_method": "vector_cosine_ops",
}


def _make_store(table: str, dim: int) -> PGVectorStore:
    return PGVectorStore.from_params(
        host=settings.pg_host,
        port=str(settings.pg_port),
        database=settings.pg_db,
        user=settings.pg_user,
        password=settings.pg_password,
        table_name=table,
        embed_dim=dim,
        use_jsonb=True,  # métadonnées en JSONB -> filtres (doc_id, element_type, ...)
        hnsw_kwargs=HNSW,
    )


@lru_cache(maxsize=1)
def text_store() -> PGVectorStore:
    return _make_store(settings.text_table, settings.text_embed_dim)


@lru_cache(maxsize=1)
def image_store() -> PGVectorStore:
    return _make_store(settings.image_table, settings.clip_dim)


def eq_filter(key: str, value) -> MetadataFilter:
    return MetadataFilter(key=key, value=value, operator=FilterOperator.EQ)


def in_filter(key: str, values: list) -> MetadataFilter:
    return MetadataFilter(key=key, value=list(values), operator=FilterOperator.IN)


def build_filters(doc_id: str | None = None, element_types: list[str] | None = None) -> MetadataFilters | None:
    flt = []
    if doc_id:
        flt.append(in_filter("source_doc", [doc_id]))
    if element_types:
        flt.append(in_filter("element_type", element_types))
    return MetadataFilters(filters=flt) if flt else None


def delete_document(doc_id: str) -> None:
    """Supprime toutes les entrées d'un document (ré-indexation idempotente)."""
    filters = MetadataFilters(filters=[in_filter("source_doc", [doc_id])])
    for store in (text_store(), image_store()):
        try:
            store.delete_nodes(filters=filters)
        except Exception as exc:  # table encore inexistante au premier lancement, etc.
            print(f"[store] delete_nodes ignoré ({store.table_name}) : {exc}")


def clear_all() -> None:
    for store in (text_store(), image_store()):
        try:
            store.clear()
        except Exception as exc:
            print(f"[store] clear ignoré : {exc}")
