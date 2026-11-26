"""Indexation en ligne de commande.

    python scripts/ingest.py data/docs/attention_is_all_you_need.pdf [--no-vlm] [--reset]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.indexing import ingest_pdf  # noqa: E402
from maintidoc.store import clear_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("pdf", nargs="+")
p.add_argument("--equipment", default="generic")
p.add_argument("--no-vlm", action="store_true", help="ne pas décrire les images avec le VLM")
p.add_argument("--reset", action="store_true", help="vider les tables vectorielles avant")
a = p.parse_args()

if a.reset:
    clear_all()
for pdf in a.pdf:
    m = ingest_pdf(pdf, equipment_type=a.equipment, use_vlm=not a.no_vlm)
    print(json.dumps({"doc_id": m["doc_id"], "stats": m["stats"]}, indent=2, ensure_ascii=False))
