from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader

# When the same document exists in several formats (the demo dataset ships .txt, .docx
# and .pdf copies of one file), load only the first of these. Loading all three would put
# every passage into the index three times, and the top-3 results could be three copies
# of the same passage.
PREFERRED_FORMATS = (".txt", ".docx", ".pdf")
LOADERS = {
    ".txt": lambda path: TextLoader(str(path), encoding="utf-8"),
    ".docx": lambda path: Docx2txtLoader(str(path)),
    ".pdf": lambda path: PyPDFLoader(str(path)),
}


class MainLoader:
    def __init__(self):
        pass

    def allfileLoader(self, data_dir="data"):
        chosen = {}
        skipped = []
        for path in sorted(Path(data_dir).rglob("*")):
            ext = path.suffix.lower()
            if ext not in LOADERS:
                continue
            key = (path.parent, path.stem)
            current = chosen.get(key)
            if current is None:
                chosen[key] = path
            elif PREFERRED_FORMATS.index(ext) < PREFERRED_FORMATS.index(current.suffix.lower()):
                skipped.append(current)
                chosen[key] = path
            else:
                skipped.append(path)

        documents = []
        for path in sorted(chosen.values()):
            documents += LOADERS[path.suffix.lower()](path).load()
        for path in skipped:
            print(f"Skipped {path} (same document already loaded in a preferred format)")
        print(f"Loaded Documents/pages: {len(documents)}")
        return documents
