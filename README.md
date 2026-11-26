# MaintiDoc — Étape 1 : RAG agentique multimodal

Assistant documentaire pour techniciens de maintenance. Cette première version est testée sur un
seul document : *Attention Is All You Need* (11 pages, 2 figures, 4 tableaux).

> MaintiDoc est une aide documentaire. Il ne pilote aucun équipement et ne remplace pas un technicien habilité.

## Architecture

```
PDF ──► Extraction ─────────────────────────────────────────────────────────────┐
        • texte : LlamaIndex PyMuPDFReader (1 Document / page) + SentenceSplitter │
        • tableaux : PyMuPDF find_tables() → markdown + légende                  │
        • images : PyMuPDF (images intégrées + rendu des figures vectorielles)   │
                                                                                  ▼
        Images ──► VLM Qwen2.5-VL (Ollama) → description texte ──┐       PostgreSQL + pgvector
               └─► CLIP ViT-B/32 → vecteur 512 ───────────────────┼──► data_maintidoc_images (CLIP)
        Passages + tableaux + descriptions ─► bge-m3 (1024) ──────┴──► data_maintidoc_text
                                                                                  │
Question ─► Agent LangChain (Qwen2.5 via Ollama, tool calling)                    │
            ├─ search_passages  (texte)            ◄──────────────────────────────┤
            ├─ search_tables    (tableaux)         ◄──────────────────────────────┤
            ├─ search_figures   (CLIP + descriptions, fusion RRF) ◄───────────────┘
            └─ read_page        (page complète, depuis le manifeste)
        ──► réponse avec citations [S#] → (document, page, element_id)
Streamlit : chargement PDF · questions · réponses · sources · figures
```

| Exigence (partie 1)          | Où dans le code |
|------------------------------|-----------------|
| 1. Document                  | `data/docs/attention_is_all_you_need.pdf` |
| 2. Extraction + indexation   | `extraction.py` (LlamaIndex + PyMuPDF), `indexing.py`, `store.py` (PGVectorStore) |
| 3. Images / CLIP / descriptions | `vision.py` (CLIP + VLM), table `data_maintidoc_images` |
| 4. RAG + LLM open source     | `retrieval.py` (recherche + RRF), `rag.py` (LangChain + Qwen/Ollama) |
| 5. Interface                 | `app.py` (Streamlit) |
| 6. Agentique LangChain       | `agent.py` (outils, gestion du contexte, repli RAG) |

Les métadonnées de chaque élément sont : `source_doc` (identifiant du document ; la clé `doc_id` est réservée par LlamaIndex), `doc_version` (sha256), `file_name`, `page`,
`element_id` (ex. `attention_is_all_you_need:p8:table1`), `element_type` (`text|table|image`),
`equipment_type`, `access_level`, ainsi que `image_path` et `caption` pour les figures.

## Démonstration

Captures prises sur l'article *Attention Is All You Need*, indexé localement. Le LLM est `qwen2.5:3b` via Ollama, sur CPU.

### Question en mode agent, avec réponse sourcée

Question : *How many attention heads does the base model use?*

L'agent appelle lui-même ses outils de recherche, puis répond **h = 8 têtes** en citant ses sources : [S1] page 5 et [S2] page 4. Le bloc « Sources » affiche les extraits cités (✅), leur page, leur identifiant et leur score.

![Question en mode agent avec réponse sourcée](docs/screenshots/01_question_agent.png)

### Barre latérale : document, VLM et mode de réponse

Elle permet de charger un PDF ou l'exemple fourni, d'activer la description des images par le VLM, de choisir le document interrogé, et de passer du mode **Agent** au mode **RAG direct**.

<img src="docs/screenshots/02_barre_laterale.png" alt="Barre latérale de MaintiDoc" width="320">

### Contenu extrait : images

Les 3 images de l'article sont extraites avec leur identifiant, leur page et leur légende ; ici la Figure 1 (architecture du Transformer, page 3). La mention `caption_only` indique que l'image a été indexée avec la légende du PDF, sans description par le VLM.

![Images extraites du PDF](docs/screenshots/03_contenu_extrait_images.png)

### Contenu extrait : texte par page

Le texte de chaque page est conservé, et l'outil `read_page` de l'agent l'utilise pour relire une page entière.

![Texte extrait page par page](docs/screenshots/04_texte_par_page.png)

## Installation

Prérequis : Python 3.10–3.12, Docker. Prévoir environ 16 Go de RAM. Un GPU est conseillé, mais tout fonctionne aussi sur CPU, plus lentement.

```bash
# 1. Services : PostgreSQL+pgvector et Ollama
cp .env.example .env
docker compose up -d

# 2. Modèles Ollama (LLM texte avec tool calling + VLM pour décrire les figures)
docker exec -it maintidoc-ollama ollama pull qwen2.5:7b
docker exec -it maintidoc-ollama ollama pull qwen2.5vl:7b    # optionnel (~6 Go)
#  (si Ollama est installé nativement : `ollama pull qwen2.5:7b` et ne lancez pas le service ollama du compose)

# 3. Environnement Python
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Machine modeste :
- dans `.env`, prenez `LLM_MODEL=qwen2.5:3b` ;
- pour les embeddings, prenez `TEXT_EMBED_MODEL=intfloat/multilingual-e5-small` avec `TEXT_EMBED_DIM=384` ;
- pour le VLM, `VLM_MODEL=moondream` ou rien (seule la légende du PDF est alors indexée) ;
- si vous changez de modèle d'embedding, réindexez avec `--reset`, car la dimension change.

## Utilisation

```bash
# Tests d'extraction (sans base ni LLM)
pytest -q

# Indexation
python scripts/ingest.py data/docs/attention_is_all_you_need.pdf --reset
#   --no-vlm  pour ne pas appeler le VLM (plus rapide)

# Question en ligne de commande
python scripts/ask.py "Quel score BLEU obtient le Transformer big en anglais-allemand ?"
python scripts/ask.py "Montre-moi le schéma de l'architecture" --rag

# Évaluation (Hit@5 / MRR, + réponses avec --generate)
python scripts/evaluate.py --generate --agent

# Interface
streamlit run app.py
```

Dans Streamlit :
- **Exemple : Attention** indexe directement le PDF fourni.
- L'onglet *Contenu extrait* montre les images avec leur description, les tableaux en markdown et le texte page par page.
- L'onglet *Recherche d'images* compare CLIP seul et la fusion RRF.

Pour vérifier ce qui est stocké dans PGVector :

```bash
docker exec -it maintidoc-pg psql -U maintidoc -c \
 "select metadata_->>'element_type' t, count(*) from data_maintidoc_text group by 1;"
```

## Choix techniques

- **bge-m3** est multilingue : une question en français retrouve correctement un passage en anglais.
- **CLIP** : les images sont encodées par `clip-ViT-B-32`. Les requêtes sont encodées par
  `clip-ViT-B-32-multilingual-v1`, qui est aligné sur le même espace, donc les requêtes en français fonctionnent.
  Comme CLIP seul est faible sur les schémas techniques, `search_figures` fusionne par RRF deux recherches :
  CLIP, et la recherche dans les descriptions générées par le VLM.
- **Tableaux** :
  - ils sont indexés en markdown, avec leur légende, comme éléments distincts du texte ;
  - un repli gère les tableaux sans traits verticaux, courants dans les articles ;
  - si aucun tableau n'est détecté mais qu'une légende « Table N » existe, la zone sous la légende est capturée.
- **Figures vectorielles** : un schéma dessiné en vectoriel n'est pas une image intégrée. S'il a une légende
  « Figure N », la zone de dessin est rendue en PNG. C'est utile pour les manuels de maintenance.
- **Agent** : il utilise `langchain.agents.create_agent` (LangChain ≥ 1.0), avec un repli sur
  `langgraph.prebuilt.create_react_agent`. Le contexte est géré ainsi :
  - historique limité à 6 messages ;
  - sorties d'outils tronquées ;
  - identifiants `[S#]` stables entre les outils ;
  - limite de récursion.
  Si l'agent échoue ou ne cherche rien, on repasse en **RAG direct**.
- **Réindexation idempotente** : les anciennes entrées du `doc_id` sont supprimées avant chaque réinsertion.

## Limites connues (étape 1)

- Pas d'OCR : un PDF scanné n'a pas de texte extractible. L'OCR local est prévu pour une étape suivante.
- Le texte des tableaux apparaît aussi dans les passages, ce qui crée des doublons sans conséquence pour la recherche.
- Pas encore de reranker ni de sortie Pydantic stricte (citations, incertitudes, clarification) : c'est l'étape 2.
- `access_level` est stocké mais pas encore filtré. Le contrôle d'accès est prévu aux étapes 3 et 4.
- La qualité du tool calling dépend du modèle : `qwen2.5:7b` est fiable, les modèles de 3B et moins le sont moins.

## Arborescence

```
app.py                      interface Streamlit
docker-compose.yml          pgvector + ollama
src/maintidoc/
  config.py  prompts.py  models.py
  extraction.py             PDF → pages / tableaux / images
  indexing.py               embeddings + PGVector + manifeste JSON
  store.py                  PGVectorStore (LlamaIndex)
  vision.py                 CLIP + description VLM
  retrieval.py              recherche texte / CLIP / RRF
  rag.py                    chaîne RAG LangChain
  agent.py                  agent LangChain + outils
scripts/ ingest.py ask.py evaluate.py init.sql
tests/   test_extraction.py questions_attention.json
data/docs/attention_is_all_you_need.pdf
```
