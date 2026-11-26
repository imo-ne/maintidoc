-- Exécuté au premier démarrage du conteneur PostgreSQL.
-- Les tables elles-mêmes sont créées par LlamaIndex (PGVectorStore) : data_maintidoc_text, data_maintidoc_images.
CREATE EXTENSION IF NOT EXISTS vector;
