"""Tests d'extraction (sans base de données ni Ollama) :  pytest -q"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.extraction import extract_pdf  # noqa: E402

PDF = ROOT / "data" / "docs" / "attention_is_all_you_need.pdf"


def test_extract_attention(tmp_path):
    ex = extract_pdf(PDF, tmp_path, render_vector_figures=True)
    assert ex.num_pages == 11
    assert len(ex.pages) == 11
    assert "Scaled Dot-Product Attention" in " ".join(p.text for p in ex.pages)

    # Figures 1 et 2 (pages 3 et 4) sont des images intégrées
    img_pages = {im.page for im in ex.images}
    assert {3, 4} <= img_pages
    assert all(Path(im.image_path).exists() for im in ex.images)
    assert any(im.caption.startswith("Figure 1") for im in ex.images)

    # Tables 1 (p.6), 2 (p.8), 3 (p.9)
    table_pages = {t.page for t in ex.tables}
    assert {6, 8, 9} <= table_pages
    assert any("28.4" in t.text for t in ex.tables if t.page == 8)
