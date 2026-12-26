import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document

from src.corpus import Coverage, load_corpus
from src.ingestion import run_ingestion


class CorpusTests(unittest.TestCase):
    @patch("src.corpus.PyPDFLoader")
    def test_counts_text_pages_separately_from_chunks(self, loader):
        with TemporaryDirectory() as root:
            (Path(root) / "sample.pdf").touch()
            loader.return_value.load.return_value = [
                Document(page_content="   "),
                Document(page_content="abcdefghij", metadata={"page": 1}),
            ]
            chunks, coverage = load_corpus(root, chunk_size=5, chunk_overlap=0)

        self.assertEqual(coverage, [Coverage("sample.pdf", 2, 1, 2)])
        self.assertEqual([chunk.metadata["page"] for chunk in chunks], [1, 1])

    @patch("src.ingestion.GoogleGenerativeAIEmbeddings")
    @patch("src.ingestion.get_config")
    @patch("src.corpus.PyPDFLoader")
    def test_no_text_preserves_an_existing_index(self, loader, config, embeddings):
        with TemporaryDirectory() as root:
            index = Path(root) / "chroma_db"
            index.mkdir()
            marker = index / "existing"
            marker.touch()
            (Path(root) / "scan.pdf").touch()
            loader.return_value.load.return_value = [Document(page_content="")]
            config.return_value = {
                "data_path": root,
                "chroma_path": index,
                "chunk_size": 2000,
                "chunk_overlap": 200,
            }

            with self.assertRaisesRegex(ValueError, "No text chunks"):
                run_ingestion()
            self.assertTrue(marker.exists())
            embeddings.assert_not_called()
