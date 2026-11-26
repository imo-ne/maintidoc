"""Question en ligne de commande.

    python scripts/ask.py "Combien de têtes d'attention utilise le modèle de base ?" [--rag]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.agent import run_agent  # noqa: E402
from maintidoc.rag import answer_question  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--rag", action="store_true", help="RAG direct au lieu de l'agent")
p.add_argument("--doc-id", default=None)
a = p.parse_args()

ans = answer_question(a.question, doc_id=a.doc_id) if a.rag else run_agent(a.question, doc_id=a.doc_id)
print(ans.answer, "\n")
for s in ans.steps:
    print(f"  outil: {s['tool']} {s['args']}")
for s in ans.cited_sources:
    print(f"  [{s.sid}] {s.doc_id} p.{s.page} {s.element_type} {s.element_id}" + (f" -> {s.image_path}" if s.image_path else ""))
print(f"\nmode={ans.mode} model={ans.model} prompt={ans.prompt_version} latence={ans.latency_s}s")
