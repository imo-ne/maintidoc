"""Évaluation sur le jeu de questions : retrieval (Hit@k, MRR) et, en option, réponses générées.

    python scripts/evaluate.py                       # retrieval seul (rapide)
    python scripts/evaluate.py --generate --agent    # + réponses de l'agent
Produit reports/eval_<date>.md
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.retrieval import hybrid_retrieve  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--questions", default=str(ROOT / "tests" / "questions_attention.json"))
p.add_argument("--k", type=int, default=5)
p.add_argument("--generate", action="store_true")
p.add_argument("--agent", action="store_true")
a = p.parse_args()

qs = json.loads(Path(a.questions).read_text(encoding="utf-8"))
rows, hits_at_k, rr = [], [], []
for q in qs:
    hits = hybrid_retrieve(q["question"], k=a.k)
    pages = [h.page for h in hits]
    exp = set(q["expected_pages"])
    rank = next((i for i, pg in enumerate(pages, 1) if pg in exp), None) if exp else None
    if exp:
        hits_at_k.append(1 if rank else 0)
        rr.append(1 / rank if rank else 0)
    row = {"id": q["id"], "question": q["question"], "expected": sorted(exp), "retrieved_pages": pages,
           "types": [h.element_type for h in hits], "rank": rank}
    if a.generate:
        if a.agent:
            from maintidoc.agent import run_agent
            ans = run_agent(q["question"])
        else:
            from maintidoc.rag import answer_question
            ans = answer_question(q["question"])
        row["answer"] = ans.answer
        row["cited_pages"] = sorted({s.page for s in ans.cited_sources})
        row["contains_ok"] = all(x.lower() in ans.answer.lower() for x in q["answer_contains"])
        row["latency_s"] = ans.latency_s
    rows.append(row)
    print(f"{q['id']}: rank={rank} pages={pages}")

hit = sum(hits_at_k) / max(1, len(hits_at_k))
mrr = sum(rr) / max(1, len(rr))
print(f"\nHit@{a.k} = {hit:.2f}   MRR@{a.k} = {mrr:.2f}   (n={len(hits_at_k)})")

out = ROOT / "reports"
out.mkdir(exist_ok=True)
f = out / f"eval_{datetime.now():%Y%m%d_%H%M}.md"
lines = [f"# Évaluation MaintiDoc — {datetime.now():%Y-%m-%d %H:%M}", "",
         f"- Hit@{a.k} : **{hit:.2f}**", f"- MRR@{a.k} : **{mrr:.2f}**", f"- Questions avec pages attendues : {len(hits_at_k)}", "",
         "| id | attendu | pages récupérées | rang |" + (" contient attendu | pages citées | latence |" if a.generate else ""),
         "|---|---|---|---|" + ("---|---|---|" if a.generate else "")]
for r in rows:
    line = f"| {r['id']} | {r['expected']} | {r['retrieved_pages']} | {r['rank']} |"
    if a.generate:
        line += f" {r['contains_ok']} | {r['cited_pages']} | {r['latency_s']}s |"
    lines.append(line)
if a.generate:
    lines += ["", "## Réponses", ""]
    for r in rows:
        lines += [f"### {r['id']} — {r['question']}", "", r["answer"], ""]
f.write_text("\n".join(lines), encoding="utf-8")
print(f"Rapport : {f}")
