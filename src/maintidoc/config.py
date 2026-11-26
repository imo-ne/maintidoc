"""Configuration centralisée (lue depuis .env / variables d'environnement)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


@dataclass(frozen=True)
class Settings:
    # PostgreSQL / PGVector
    pg_host: str = field(default_factory=lambda: _env("PG_HOST", "localhost"))
    pg_port: int = field(default_factory=lambda: int(_env("PG_PORT", "5432")))
    pg_user: str = field(default_factory=lambda: _env("PG_USER", "maintidoc"))
    pg_password: str = field(default_factory=lambda: _env("PG_PASSWORD", "maintidoc"))
    pg_db: str = field(default_factory=lambda: _env("PG_DB", "maintidoc"))
    text_table: str = field(default_factory=lambda: _env("TEXT_TABLE", "maintidoc_text"))
    image_table: str = field(default_factory=lambda: _env("IMAGE_TABLE", "maintidoc_images"))

    # Ollama
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:7b"))
    llm_num_ctx: int = field(default_factory=lambda: int(_env("LLM_NUM_CTX", "4096")))
    vlm_model: str = field(default_factory=lambda: _env("VLM_MODEL", "qwen2.5vl:7b"))

    # Embeddings
    text_embed_model: str = field(default_factory=lambda: _env("TEXT_EMBED_MODEL", "BAAI/bge-m3"))
    text_embed_dim: int = field(default_factory=lambda: int(_env("TEXT_EMBED_DIM", "1024")))
    clip_image_model: str = field(default_factory=lambda: _env("CLIP_IMAGE_MODEL", "clip-ViT-B-32"))
    clip_text_model: str = field(
        default_factory=lambda: _env("CLIP_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1")
    )
    clip_dim: int = field(default_factory=lambda: int(_env("CLIP_DIM", "512")))

    # Découpage
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "512")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "64")))

    # Fichiers
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")).resolve())

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"


settings = Settings()
