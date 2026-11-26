"""Chargement paresseux (une seule fois) des modèles open source."""
from __future__ import annotations

from functools import lru_cache

from .config import settings


@lru_cache(maxsize=1)
def text_embedder():
    """Embeddings texte open source (HuggingFace, ex. BAAI/bge-m3) au format LlamaIndex."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=settings.text_embed_model, embed_batch_size=16)


@lru_cache(maxsize=1)
def clip_image_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.clip_image_model)


@lru_cache(maxsize=1)
def clip_text_encoder():
    """Encodeur texte multilingue aligné sur l'espace de clip-ViT-B-32 (requêtes en français OK)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.clip_text_model)


@lru_cache(maxsize=1)
def chat_llm(temperature: float = 0.1):
    """LLM open source (Qwen via Ollama) au format LangChain."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=settings.llm_num_ctx,
    )


def ollama_client():
    import ollama

    return ollama.Client(host=settings.ollama_base_url)


def ollama_has_model(name: str) -> bool:
    """Vrai si le modèle est disponible localement dans Ollama."""
    if not name:
        return False
    try:
        resp = ollama_client().list()
        models = getattr(resp, "models", None) or resp.get("models", [])
        names = {getattr(m, "model", None) or m.get("model") or m.get("name") for m in models}
        return name in names or f"{name}:latest" in names
    except Exception:
        return False
