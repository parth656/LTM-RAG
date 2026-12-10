"""End-to-end test of load -> chunk -> index -> retrieve with fake embeddings.

No model download and no API key needed. Run from the repository root:
    python -m unittest discover -s tests -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chromadb.api.shared_system_client import SharedSystemClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from scripts import ingest
from src.docloader import MainLoader
from src.retriever import mainRetriever
from src.vectorization import Vectorizer


class InTempProject(unittest.TestCase):
    """Each test runs in an empty temporary folder, because the code uses relative paths."""

    def setUp(self):
        # Chroma caches an open client per (relative) folder name for the whole process, so a
        # client from an earlier test's deleted folder would be reused. Start every test clean.
        SharedSystemClient.clear_system_cache()
        self.addCleanup(SharedSystemClient.clear_system_cache)
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        Path("data").mkdir()
        patcher = mock.patch("src.vectorization.HuggingFaceEmbeddings", lambda **kw: DeterministicFakeEmbedding(size=32))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def quiet(self, fn, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            result = fn(*args, **kwargs)
        return result, out.getvalue()


class LoaderTests(InTempProject):
    def test_same_document_in_several_formats_is_loaded_once(self):
        Path("data/report.txt").write_text("Alpha company revenue grew.", encoding="utf-8")
        Path("data/report.pdf").write_bytes(b"not a real pdf")   # would raise if it were parsed
        Path("data/other.txt").write_text("Beta company hired staff.", encoding="utf-8")
        docs, out = self.quiet(MainLoader().allfileLoader)
        self.assertEqual(sorted(Path(d.metadata["source"]).name for d in docs), ["other.txt", "report.txt"])
        self.assertIn("Skipped", out)


class IndexTests(InTempProject):
    def write_corpus(self):
        Path("data/a.txt").write_text(("Apples are red fruit grown in orchards. " * 20), encoding="utf-8")
        Path("data/b.txt").write_text(("Boats float on water and carry cargo. " * 20), encoding="utf-8")

    def test_missing_index_gives_a_clear_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            self.quiet(Vectorizer().hfembedder)
        self.assertIn("python -m scripts.ingest", str(ctx.exception))

    def test_ingest_builds_index_and_retrieval_returns_chunks(self):
        self.write_corpus()
        code, _ = self.quiet(ingest.main, [])
        self.assertEqual(code, 0)
        self.assertTrue(Path("chroma_db").exists())
        store, _ = self.quiet(Vectorizer().hfembedder)
        context = mainRetriever().TopKRetriever("apples", store, 3)
        self.assertEqual(context.count("\n\n"), 2)       # three chunks joined
        self.assertTrue(("Apples" in context) or ("Boats" in context))

    def test_second_ingest_does_nothing_until_rebuild(self):
        self.write_corpus()
        self.quiet(ingest.main, [])
        marker = Path("chroma_db/keep.txt")
        marker.write_text("x")
        _, out = self.quiet(ingest.main, [])
        self.assertIn("already exists", out)
        self.assertTrue(marker.exists())
        # The command line starts a fresh process each time; in-process we must drop Chroma's handle.
        SharedSystemClient.clear_system_cache()
        self.quiet(ingest.main, ["--rebuild"])
        self.assertFalse(marker.exists())
        self.assertTrue(Path("chroma_db").exists())

    def test_ingest_with_empty_data_folder_stops_with_message(self):
        with self.assertRaises(SystemExit) as ctx:
            self.quiet(ingest.main, [])
        self.assertIn("No documents", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
