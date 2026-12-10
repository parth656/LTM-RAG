# LTM-RAG architecture

## Ingestion (`python -m scripts.ingest`)

1. `src/docloader.py` loads `.txt`, `.docx` and `.pdf` files under `data/`. If the same document exists in several formats it loads one (`.txt` before `.docx` before `.pdf`).
2. `src/chunking.py` splits the text: `RecursiveCharacterTextSplitter` with 500 characters and 100 overlap by default, or `SemanticChunker` with `--chunking semantic`.
3. `src/vectorization.py` embeds the chunks with `sentence-transformers/all-MiniLM-L6-v2` and stores them in a Chroma collection in `chroma_db/`.

## Query (`python -m scripts.generation`)

1. The question is embedded and `src/retriever.py` returns the 3 most similar chunks.
2. `scripts/generation.py` puts the chunks and the question in a prompt and asks `gemini-3.1-flash-lite` for a short, technical answer. `GEMINI_API_KEY` comes from `.env`.

## Things to know

- The index depends on the data, the chunking mode and the embedding model. Rebuild it (`--rebuild`) when any of them changes.
- Source metadata is stored with each chunk but is not shown in the answer yet.
- Retrieved text goes into the prompt as it is, so only index documents you trust.
