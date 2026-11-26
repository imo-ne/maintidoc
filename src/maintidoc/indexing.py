"""Indexation dans PGVector : passages, tableaux, descriptions d'images (texte) + vecteurs CLIP (images)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode, TextNode

from .config import settings
from .extraction import Extraction, extract_pdf
from .models import text_embedder
from .store import delete_document, image_store, text_store
from .vision import describe_image, embed_images

Progress = Callable[[str, float], None]


def _noop(msg: str, frac: float) -> None:
    print(f"[{frac:4.0%}] {msg}")


def _base_meta(ex: Extraction, equipment_type: str, access_level: str) -> dict:
    # NB : clé "source_doc" et non "doc_id" — LlamaIndex écrase "doc_id" (ref_doc_id) dans PGVector
    return {
        "source_doc": ex.doc_id,
        "doc_version": ex.doc_version,
        "file_name": ex.file_name,
        "equipment_type": equipment_type,
        "access_level": access_level,
    }


def _hide_meta(node: TextNode) -> TextNode:
    """Les métadonnées ne polluent ni l'embedding ni le texte donné au LLM (le contexte est formaté à part)."""
    keys = list(node.metadata.keys())
    node.excluded_embed_metadata_keys = keys
    node.excluded_llm_metadata_keys = keys
    return node


def image_node_text(caption: str, description: str, page: int) -> str:
    parts = [f"[Figure, page {page}]"]
    if caption:
        parts.append(f"Légende du document : {caption}")
    if description and description != caption:
        parts.append(f"Description : {description}")
    return "\n".join(parts)


def ingest_pdf(
    pdf_path: str | Path,
    equipment_type: str = "generic",
    access_level: str = "public",
    use_vlm: bool = True,
    progress: Progress | None = None,
) -> dict:
    progress = progress or _noop
    pdf_path = Path(pdf_path)

    # 1) Extraction -----------------------------------------------------------
    progress("Extraction du PDF (texte, tableaux, images)…", 0.05)
    ex = extract_pdf(pdf_path, settings.images_dir)
    base = _base_meta(ex, equipment_type, access_level)
    progress(f"Extrait : {ex.stats()}", 0.15)

    # Ré-indexation idempotente : on retire l'ancienne version du document
    delete_document(ex.doc_id)

    # 2) Passages texte ---------------------------------------------------------
    splitter = SentenceSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    text_nodes: list[TextNode] = []
    for page_doc in ex.pages:
        pno = page_doc.metadata["page"]
        if not page_doc.text.strip():
            continue  # page vide / scannée (OCR prévu ultérieurement)
        for ci, node in enumerate(splitter.get_nodes_from_documents([page_doc])):
            node.metadata = {
                **base,
                "page": pno,
                "element_type": "text",
                "element_id": f"{ex.doc_id}:p{pno}:text{ci + 1}",
            }
            text_nodes.append(_hide_meta(node))

    # 3) Tableaux ---------------------------------------------------------------
    table_nodes = []
    for t in ex.tables:
        body = f"{t.caption}\n\n{t.text}" if t.caption else t.text
        table_nodes.append(
            _hide_meta(
                TextNode(
                    text=body,
                    metadata={**base, "page": t.page, "element_type": "table", "element_id": t.element_id,
                              "caption": t.caption, "extraction": t.extra.get("extraction", "")},
                )
            )
        )

    # 4) Images : description (VLM ou légende) + CLIP -------------------------------
    image_caption_nodes, clip_nodes = [], []
    for i, img in enumerate(ex.images, 1):
        progress(f"Description de l'image {i}/{len(ex.images)} (page {img.page})…",
                 0.2 + 0.4 * i / max(1, len(ex.images)))
        desc, method = describe_image(img.image_path, img.page, img.caption, use_vlm=use_vlm)
        img.extra["description"] = desc
        img.extra["description_method"] = method
        meta = {**base, "page": img.page, "element_type": "image", "element_id": img.element_id,
                "image_path": img.image_path, "caption": img.caption, "description_method": method}
        txt = image_node_text(img.caption, desc, img.page)
        image_caption_nodes.append(_hide_meta(TextNode(text=txt, metadata=dict(meta))))
        clip_nodes.append(_hide_meta(TextNode(text=txt, metadata=dict(meta))))

    # 5) Embeddings texte + écriture PGVector ---------------------------------------
    all_text = text_nodes + table_nodes + image_caption_nodes
    progress(f"Embeddings texte ({settings.text_embed_model}) de {len(all_text)} éléments…", 0.65)
    embedder = text_embedder()
    vecs = embedder.get_text_embedding_batch(
        [n.get_content(metadata_mode=MetadataMode.EMBED) for n in all_text], show_progress=False
    )
    for n, v in zip(all_text, vecs):
        n.embedding = v
    text_store().add(all_text)

    if clip_nodes:
        progress(f"Embeddings CLIP de {len(clip_nodes)} images…", 0.85)
        for n, v in zip(clip_nodes, embed_images([n.metadata["image_path"] for n in clip_nodes])):
            n.embedding = v
        image_store().add(clip_nodes)

    # 6) Manifeste (pages, tableaux, images) : utilisé par l'outil read_page et l'UI -------
    manifest = {
        "doc_id": ex.doc_id,
        **base,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(pdf_path.resolve()),
        "stats": {**ex.stats(), "text_chunks": len(text_nodes)},
        "models": {"text_embed": settings.text_embed_model, "clip": settings.clip_image_model,
                   "vlm": settings.vlm_model if use_vlm else None},
        "pages": {str(p.metadata["page"]): p.text for p in ex.pages},
        "tables": [t.to_dict() for t in ex.tables],
        "images": [im.to_dict() for im in ex.images],
    }
    settings.manifests_dir.mkdir(parents=True, exist_ok=True)
    (settings.manifests_dir / f"{ex.doc_id}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    progress("Indexation terminée.", 1.0)
    return manifest


def load_manifest(doc_id: str) -> dict | None:
    p = settings.manifests_dir / f"{doc_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def list_manifests() -> list[dict]:
    if not settings.manifests_dir.exists():
        return []
    out = []
    for p in sorted(settings.manifests_dir.glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        out.append({k: m[k] for k in ("doc_id", "file_name", "doc_version", "indexed_at", "stats")})
    return out
