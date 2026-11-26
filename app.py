"""Interface Streamlit MaintiDoc — étape 1.

Lancement :  streamlit run app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from maintidoc.config import settings  # noqa: E402

st.set_page_config(page_title="MaintiDoc", page_icon="🛠️", layout="wide")

SAMPLE_PDF = Path(__file__).parent / "data" / "docs" / "attention_is_all_you_need.pdf"


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Chargement des modèles (embeddings, CLIP)…")
def warmup():
    from maintidoc.models import clip_text_encoder, text_embedder

    text_embedder()
    clip_text_encoder()
    return True


def health() -> dict:
    from maintidoc.models import ollama_has_model

    status = {}
    try:
        import psycopg2

        psycopg2.connect(host=settings.pg_host, port=settings.pg_port, user=settings.pg_user,
                         password=settings.pg_password, dbname=settings.pg_db, connect_timeout=3).close()
        status["PostgreSQL / PGVector"] = True
    except Exception:
        status["PostgreSQL / PGVector"] = False
    status[f"LLM {settings.llm_model}"] = ollama_has_model(settings.llm_model)
    status[f"VLM {settings.vlm_model}"] = ollama_has_model(settings.vlm_model)
    return status


def run_ingest(pdf_path: Path, equipment: str, use_vlm: bool):
    from maintidoc.indexing import ingest_pdf

    bar = st.progress(0.0, text="Démarrage…")
    manifest = ingest_pdf(pdf_path, equipment_type=equipment, use_vlm=use_vlm,
                          progress=lambda msg, f: bar.progress(min(f, 1.0), text=msg))
    st.session_state.doc_id = manifest["doc_id"]
    st.success(f"Indexé : {manifest['file_name']} — {manifest['stats']}")


def show_sources(ans):
    kinds = {"text": "📄 passage", "table": "📊 tableau", "image": "🖼️ figure"}
    cited = set(ans.cited)
    with st.expander(f"Sources ({len(ans.cited) or 0} citées / {len(ans.sources)} récupérées)", expanded=False):
        for s in ans.sources:
            mark = "✅" if s.sid in cited else "▫️"
            st.markdown(f"{mark} **[{s.sid}]** {kinds.get(s.element_type, s.element_type)} — "
                        f"`{s.doc_id}` p.{s.page} — `{s.element_id}` — score {s.score:.3f}")
            if s.image_path and Path(s.image_path).exists():
                st.image(s.image_path, width=320)
            st.caption(s.snippet[:600] + ("…" if len(s.snippet) > 600 else ""))
    if ans.steps:
        with st.expander(f"Raisonnement de l'agent ({len(ans.steps)} appels d'outils)"):
            for i, step in enumerate(ans.steps, 1):
                st.markdown(f"{i}. `{step['tool']}` ← `{step['args']}`")
    st.caption(f"mode : {ans.mode} · modèle : {ans.model} · prompt {ans.prompt_version} · {ans.latency_s}s")


def show_cited_images(ans):
    imgs = [s for s in ans.cited_sources if s.image_path and Path(s.image_path).exists()]
    if imgs:
        cols = st.columns(min(3, len(imgs)))
        for c, s in zip(cols, imgs):
            c.image(s.image_path, caption=f"[{s.sid}] page {s.page}")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🛠️ MaintiDoc")
    st.caption("Étape 1 — RAG agentique multimodal")

    with st.expander("État des services", expanded=False):
        for name, ok in health().items():
            st.markdown(f"{'🟢' if ok else '🔴'} {name}")

    st.subheader("1. Document")
    uploaded = st.file_uploader("Charger un PDF", type=["pdf"])
    equipment = st.text_input("Type d'équipement", value="generic")
    use_vlm = st.checkbox(f"Décrire les images avec le VLM ({settings.vlm_model})", value=True,
                          help="Sinon, seule la légende du PDF est indexée pour chaque figure.")

    c1, c2 = st.columns(2)
    if c1.button("Indexer le PDF", disabled=uploaded is None):
        tmp_dir = Path(tempfile.mkdtemp())
        pdf_path = tmp_dir / uploaded.name
        pdf_path.write_bytes(uploaded.getbuffer())
        run_ingest(pdf_path, equipment, use_vlm)
    if SAMPLE_PDF.exists() and c2.button("Exemple : Attention"):
        run_ingest(SAMPLE_PDF, equipment, use_vlm)

    from maintidoc.indexing import list_manifests

    docs = list_manifests()
    if docs:
        ids = [d["doc_id"] for d in docs]
        current = st.session_state.get("doc_id", ids[-1])
        st.session_state.doc_id = st.selectbox("Document interrogé", ids,
                                               index=ids.index(current) if current in ids else 0)
    st.subheader("2. Mode")
    mode = st.radio("Mode de réponse", ["Agent (LangChain + outils)", "RAG direct"], index=0)
    if st.button("Effacer la conversation"):
        st.session_state.messages = []


# ------------------------------------------------------------------ main
doc_id = st.session_state.get("doc_id")
tab_chat, tab_doc, tab_img = st.tabs(["💬 Questions", "📑 Contenu extrait", "🔎 Recherche d'images"])

with tab_chat:
    if not doc_id:
        st.info("Chargez et indexez un PDF dans la barre latérale (ou cliquez sur « Exemple : Attention »).")
    st.session_state.setdefault("messages", [])
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("ans"):
                show_cited_images(m["ans"])
                show_sources(m["ans"])

    question = st.chat_input("Posez une question technique…", disabled=not doc_id)
    if question:
        warmup()
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Recherche et génération…"):
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
                if mode.startswith("Agent"):
                    from maintidoc.agent import run_agent

                    ans = run_agent(question, history=history, doc_id=doc_id)
                else:
                    from maintidoc.rag import answer_question

                    ans = answer_question(question, doc_id=doc_id)
            st.markdown(ans.answer)
            show_cited_images(ans)
            show_sources(ans)
        st.session_state.messages += [{"role": "user", "content": question},
                                      {"role": "assistant", "content": ans.answer, "ans": ans}]

with tab_doc:
    from maintidoc.indexing import load_manifest

    man = load_manifest(doc_id) if doc_id else None
    if not man:
        st.info("Aucun document indexé.")
    else:
        st.markdown(f"**{man['file_name']}** · version `{man['doc_version']}` · indexé le {man['indexed_at'][:19]}")
        st.json(man["stats"], expanded=False)
        st.subheader(f"Images ({len(man['images'])})")
        for im in man["images"]:
            c1, c2 = st.columns([1, 2])
            if Path(im["image_path"]).exists():
                c1.image(im["image_path"])
            c2.markdown(f"**{im['element_id']}** — page {im['page']} — "
                        f"{im['extra'].get('description_method', '')}")
            c2.caption(im["caption"] or "(sans légende)")
            c2.write(im["extra"].get("description", ""))
        st.subheader(f"Tableaux ({len(man['tables'])})")
        for t in man["tables"]:
            with st.expander(f"{t['element_id']} — p.{t['page']} — {t['caption'][:80]}"):
                st.markdown(t["text"])
        st.subheader("Texte par page")
        page = st.number_input("Page", 1, man["stats"]["pages"], 1)
        st.text(man["pages"].get(str(page), ""))

with tab_img:
    q = st.text_input("Décrivez la figure recherchée (FR ou EN)", placeholder="schéma de l'architecture encodeur-décodeur")
    if q and doc_id:
        warmup()
        from maintidoc.retrieval import search_figures, search_images_clip

        c1, c2 = st.columns(2)
        c1.markdown("**CLIP seul**")
        for h in search_images_clip(q, k=3, doc_id=doc_id):
            c1.image(h.image_path, caption=f"p.{h.page} · cos={h.score:.3f}", width=260)
        c2.markdown("**Fusion RRF (CLIP + descriptions)**")
        for h in search_figures(q, k=3, doc_id=doc_id):
            c2.image(h.image_path, caption=f"p.{h.page} · rrf={h.score:.4f}", width=260)
