"""Build the Chroma index from the files in data/.

    python -m scripts.ingest                      # build (does nothing if chroma_db/ exists)
    python -m scripts.ingest --rebuild            # delete chroma_db/ and build again
    python -m scripts.ingest --chunking semantic  # semantic chunking instead of 500/100 recursive
"""
import argparse
import shutil
from pathlib import Path

from src.chunking import Chunker
from src.docloader import MainLoader
from src.vectorization import CHROMA_DIR, Vectorizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunking", choices=["recursive", "semantic"], default="recursive")
    parser.add_argument("--rebuild", action="store_true", help="delete the existing index first")
    args = parser.parse_args(argv)

    if Path(CHROMA_DIR).exists():
        if not args.rebuild:
            print(f"'{CHROMA_DIR}/' already exists; nothing to do. Use --rebuild to build it again.")
            return 0
        shutil.rmtree(CHROMA_DIR)

    documents = MainLoader().allfileLoader()
    if not documents:
        raise SystemExit("No documents found in data/. Add .txt, .docx or .pdf files first.")
    chunker = Chunker()
    chunks = chunker.semantic(documents) if args.chunking == "semantic" else chunker.recursiveoverlap(documents)
    print(f"Created {len(chunks)} chunks")
    Vectorizer().hfembedder(chunks)
    print(f"Index saved in '{CHROMA_DIR}/'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
