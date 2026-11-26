"""Extraction d'un PDF : texte (LlamaIndex PyMuPDFReader), tableaux et images (PyMuPDF).

Chaque élément conserve : doc_id, version, page, element_id, type, légende, bbox.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
from llama_index.core import Document
from llama_index.readers.file import PyMuPDFReader
from PIL import Image

CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.|Table|Tableau|Tab\.)\s*\d+", re.IGNORECASE)
TABLE_CAP_RE = re.compile(r"^\s*(Table|Tableau|Tab\.)\s*\d+", re.IGNORECASE)
FIG_CAP_RE = re.compile(r"^\s*(Figure|Fig\.)\s*\d+", re.IGNORECASE)

MIN_IMG_PX = 80          # ignore icônes / puces
MIN_IMG_PAGE_RATIO = 0.01  # ignore images < 1 % de la page


@dataclass
class Element:
    element_id: str
    element_type: str  # "table" | "image"
    page: int
    text: str  # markdown du tableau, ou légende de la figure
    caption: str = ""
    image_path: str | None = None
    bbox: list[float] | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Extraction:
    doc_id: str
    doc_version: str
    file_name: str
    num_pages: int
    pages: list[Document]
    tables: list[Element]
    images: list[Element]

    def stats(self) -> dict:
        return {
            "pages": self.num_pages,
            "tables": len(self.tables),
            "images": len(self.images),
            "chars": sum(len(p.text) for p in self.pages),
        }


# ---------------------------------------------------------------- utilitaires
def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", Path(name).stem).strip("_").lower()
    return s or "document"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _clean(txt: str) -> str:
    txt = re.sub(r"-\n(\w)", r"\1", txt)  # césures
    return re.sub(r"\s+", " ", txt).strip()


def _caption_blocks(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    out = []
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text = b[:5]
        if len(b) > 6 and b[6] != 0:  # bloc image
            continue
        if CAPTION_RE.match(text):
            out.append((fitz.Rect(x0, y0, x1, y1), _clean(text)))
    return out


def _nearest_caption(rect: fitz.Rect, captions, kind_re: re.Pattern, max_dist: float = 120) -> tuple[str, fitz.Rect | None]:
    """Légende la plus proche verticalement (au-dessus ou en dessous) d'un rectangle."""
    best, best_d = ("", None), max_dist
    for crect, ctext in captions:
        if not kind_re.match(ctext):
            continue
        d = min(abs(crect.y0 - rect.y1), abs(rect.y0 - crect.y1))
        if d < best_d:
            best, best_d = (ctext, crect), d
    return best


def _table_to_markdown(tab) -> str:
    try:
        md = tab.to_markdown()
        if md and md.strip():
            return md.strip()
    except Exception:
        pass
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in tab.extract()]
    if not rows:
        return ""
    head, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


# ---------------------------------------------------------------- tableaux
def _extract_tables(page: fitz.Page, pno: int, doc_id: str) -> list[Element]:
    captions = _caption_blocks(page)
    has_table_caption = any(TABLE_CAP_RE.match(c) for _, c in captions)

    tables = []
    try:
        tables = list(page.find_tables().tables)
    except Exception:
        pass
    # Tableaux « booktabs » (traits horizontaux seulement, ex. articles scientifiques)
    if not tables and has_table_caption:
        try:
            tables = list(page.find_tables(vertical_strategy="text", horizontal_strategy="lines").tables)
        except Exception:
            tables = []
    tables = [t for t in tables if t.row_count >= 2 and t.col_count >= 2]

    out: list[Element] = []
    used_captions = set()
    for i, tab in enumerate(tables, 1):
        rect = fitz.Rect(tab.bbox)
        caption, crect = _nearest_caption(rect, captions, TABLE_CAP_RE, max_dist=60)
        if crect is not None:
            used_captions.add(caption)
        md = _table_to_markdown(tab)
        if not md:
            continue
        out.append(
            Element(
                element_id=f"{doc_id}:p{pno}:table{i}",
                element_type="table",
                page=pno,
                text=md,
                caption=caption,
                bbox=list(rect),
                extra={"extraction": "pymupdf_find_tables", "rows": tab.row_count, "cols": tab.col_count},
            )
        )

    # Repli : légende "Table N" sans tableau détecté -> on prend la zone sous la légende.
    for crect, ctext in captions:
        if not TABLE_CAP_RE.match(ctext) or ctext in used_captions:
            continue
        zone = fitz.Rect(page.rect.x0, crect.y1, page.rect.x1, min(page.rect.y1, crect.y1 + 230))
        raw = page.get_text("text", clip=zone, sort=True).strip()
        if len(raw) < 40:
            continue
        out.append(
            Element(
                element_id=f"{doc_id}:p{pno}:table{len(out) + 1}",
                element_type="table",
                page=pno,
                text=raw,
                caption=ctext,
                bbox=list(zone),
                extra={"extraction": "caption_region_fallback"},
            )
        )
    return out


# ---------------------------------------------------------------- images
def _save_png(pix: fitz.Pixmap, path: Path) -> tuple[int, int]:
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    img.save(path, "PNG")
    return img.size


def _extract_images(doc: fitz.Document, page: fitz.Page, pno: int, doc_id: str, out_dir: Path,
                    seen_xrefs: set, render_vector_figures: bool) -> list[Element]:
    captions = _caption_blocks(page)
    page_area = page.rect.width * page.rect.height
    out: list[Element] = []

    # 1) Images matricielles intégrées
    for img in page.get_images(full=True):
        xref, smask = img[0], img[1]
        if xref in seen_xrefs:
            continue
        try:
            rects = page.get_image_rects(xref)
            rect = rects[0] if rects else fitz.Rect(0, 0, 0, 0)
            pix = fitz.Pixmap(doc, xref)
            if pix.width < MIN_IMG_PX or pix.height < MIN_IMG_PX:
                continue
            if rects and (rect.width * rect.height) / page_area < MIN_IMG_PAGE_RATIO:
                continue
            if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            if smask:
                pix = fitz.Pixmap(pix, fitz.Pixmap(doc, smask))
        except Exception as exc:
            print(f"[extraction] image xref={xref} p{pno} ignorée : {exc}")
            continue
        seen_xrefs.add(xref)
        idx = len(out) + 1
        path = out_dir / f"p{pno}_img{idx}.png"
        w, h = _save_png(pix, path)
        caption, _ = _nearest_caption(rect, captions, FIG_CAP_RE, max_dist=200)
        out.append(
            Element(
                element_id=f"{doc_id}:p{pno}:img{idx}",
                element_type="image",
                page=pno,
                text=caption,
                caption=caption,
                image_path=str(path),
                bbox=list(rect),
                extra={"source": "embedded", "width": w, "height": h},
            )
        )

    # 2) Figures vectorielles (schémas dessinés) : légende "Figure N" sans image -> rendu de la zone
    if render_vector_figures:
        for crect, ctext in captions:
            if not FIG_CAP_RE.match(ctext) or any(e.caption == ctext for e in out):
                continue
            drawings = [d["rect"] for d in page.get_drawings()
                        if d["rect"].y1 <= crect.y0 + 5 and d["rect"].y0 >= crect.y0 - 450]
            if len(drawings) < 5:
                continue
            zone = fitz.Rect(drawings[0])
            for r in drawings[1:]:
                zone |= r
            zone = (zone + (-6, -6, 6, 6)) & page.rect
            if zone.width * zone.height / page_area < 0.03:
                continue
            idx = len(out) + 1
            path = out_dir / f"p{pno}_fig{idx}.png"
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=zone)
            w, h = _save_png(pix, path)
            out.append(
                Element(
                    element_id=f"{doc_id}:p{pno}:img{idx}",
                    element_type="image",
                    page=pno,
                    text=ctext,
                    caption=ctext,
                    image_path=str(path),
                    bbox=list(zone),
                    extra={"source": "vector_render", "width": w, "height": h},
                )
            )
    return out


# ---------------------------------------------------------------- point d'entrée
def extract_pdf(pdf_path: str | Path, images_root: Path, doc_id: str | None = None,
                render_vector_figures: bool = True) -> Extraction:
    pdf_path = Path(pdf_path)
    doc_id = doc_id or slugify(pdf_path.name)
    version = file_sha(pdf_path)
    out_dir = images_root / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    # Texte : lecteur LlamaIndex (un Document par page)
    reader_docs = PyMuPDFReader().load_data(file_path=pdf_path)
    pages: list[Document] = []
    for i, d in enumerate(reader_docs, 1):
        pno = int(d.metadata.get("source", i))
        pages.append(Document(text=d.text, metadata={"page": pno}))

    # Tableaux et images : PyMuPDF
    tables: list[Element] = []
    images: list[Element] = []
    seen: set = set()
    with fitz.open(pdf_path) as doc:
        n = doc.page_count
        for pno0 in range(n):
            page = doc[pno0]
            tables += _extract_tables(page, pno0 + 1, doc_id)
            images += _extract_images(doc, page, pno0 + 1, doc_id, out_dir, seen, render_vector_figures)

    return Extraction(
        doc_id=doc_id,
        doc_version=version,
        file_name=pdf_path.name,
        num_pages=n,
        pages=pages,
        tables=tables,
        images=images,
    )
