# LTM-RAG: question answering over company documents

A small retrieval-augmented generation (RAG) demo that runs in the terminal. It indexes the documents in `data/`, retrieves the 3 passages most similar to your question, and asks Gemini to answer from them.

> Answers come from an LLM and can be wrong or incomplete. The demo data is a snapshot compiled in July 2026, not a live or official source.

## The demo data

`data/deep_realtime_company_dataset_2026.*` is one dataset in three formats (.txt, .docx, .pdf). It covers LTM, Google, Amazon, Apollo Hospitals, Microsoft and Commvault, compiled on 2026-07-10, and starts with a source index of URLs. When a document exists in several formats, the loader reads only one (preferring .txt, then .docx, then .pdf), so passages are not indexed three times.

## How it works

```text
data/ (.txt, .docx, .pdf)  ->  src/docloader.py      load, one file per document
                           ->  src/chunking.py       recursive splitter, 500 characters, 100 overlap
                           ->  src/vectorization.py  all-MiniLM-L6-v2 embeddings -> Chroma in chroma_db/
question                   ->  src/retriever.py      top 3 chunks
                           ->  scripts/generation.py Gemini (gemini-3.1-flash-lite) writes the answer
```

## Run it

```bash
git clone https://github.com/parth656/LTM-RAG.git
cd LTM-RAG
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your GEMINI_API_KEY in .env

python -m scripts.ingest         # build the index (first run downloads the embedding model)
python -m scripts.generation     # ask questions; type exit to quit
```

The index is not stored in git. `python -m scripts.ingest` builds it, `--rebuild` deletes and rebuilds it (do this after changing the data), and `--chunking semantic` uses semantic chunking instead of the default recursive splitter. `scripts/testretrieval.py` is an older manual check: it builds the index (when none exists) with semantic chunking and prints the top 3 chunks for one question.

## Tests

```bash
python -m unittest discover -s tests -v
```

The 5 tests cover loading (including the one-file-per-document rule), indexing and retrieval, and the error messages. They use fake embeddings, so they need no model download or API key, and they run on every push through GitHub Actions.

## Known limitations

- No evaluation has been run: there is no question set and no retrieval or answer-quality measurement.
- Answers do not show which source passage they came from.
- Each question is answered on its own; there is no conversation memory.
- Dependencies in `requirements.txt` are not pinned, so a future install may behave differently.
- Retrieved text is placed in the prompt without filtering, so a malicious document could try to steer the answer. Only index documents you trust.
