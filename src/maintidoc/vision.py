"""Traitement des images : embeddings CLIP + description textuelle par un VLM (Ollama)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .config import settings
from .models import clip_image_encoder, clip_text_encoder, ollama_client, ollama_has_model
from .prompts import IMAGE_CAPTION_PROMPT


def embed_images(paths: list[str | Path]) -> list[list[float]]:
    """Vecteurs CLIP (normalisés) des images."""
    if not paths:
        return []
    imgs = [Image.open(p).convert("RGB") for p in paths]
    vecs = clip_image_encoder().encode(imgs, batch_size=8, normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vecs, dtype=np.float32).tolist()


def embed_text_for_images(query: str) -> list[float]:
    """Vecteur CLIP d'une requête texte (FR/EN) dans le même espace que les images."""
    vec = clip_text_encoder().encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    return np.asarray(vec, dtype=np.float32).tolist()


def vlm_available() -> bool:
    return ollama_has_model(settings.vlm_model)


def describe_image(path: str | Path, page: int, hint: str = "", use_vlm: bool = True) -> tuple[str, str]:
    """Retourne (description, méthode). Méthode = 'vlm:<modèle>' ou 'caption_only'.

    Si le VLM n'est pas disponible, on se replie sur la légende extraite du PDF,
    pour que l'image reste interrogeable par le texte.
    """
    if use_vlm and vlm_available():
        try:
            resp = ollama_client().chat(
                model=settings.vlm_model,
                messages=[
                    {
                        "role": "user",
                        "content": IMAGE_CAPTION_PROMPT.format(page=page, hint=hint or ""),
                        "images": [str(path)],
                    }
                ],
                options={"temperature": 0.1},
            )
            content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
            return content.strip(), f"vlm:{settings.vlm_model}"
        except Exception as exc:
            print(f"[vision] VLM indisponible pour {path} : {exc}")
    fallback = hint or f"Figure sans légende, page {page}."
    return fallback, "caption_only"
