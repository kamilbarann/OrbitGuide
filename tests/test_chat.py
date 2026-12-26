import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from src.brain import get_astro_answer, group_sources


def passage(source, page=None):
    return Document(page_content="Test", metadata={"source": source, "page": page})


class ChatTests(unittest.TestCase):
    def test_group_pages_in_numeric_order_without_truncating_names(self):
        prefix = "Convention_on_Registration_of_Objects_Launched"
        first, second = prefix + "_a.pdf", prefix + "_b.pdf"
        docs = [
            passage("data/" + first, 10),
            passage("data/" + second, 0),
            passage("data\\" + first, 1),
            passage("data/" + first, 1),
        ]
        self.assertEqual(
            group_sources(docs),
            [{"name": first, "pages": [2, 11]}, {"name": second, "pages": [1]}],
        )

    def test_missing_metadata_does_not_invent_a_page(self):
        docs = [passage("file.pdf"), passage("file.pdf", -1), passage(None)]
        self.assertEqual(group_sources(docs), [{"name": "file.pdf", "pages": []}])

    @patch("src.brain.get_rag_chain")
    def test_only_standalone_greetings_hide_sources(self, get_chain):
        get_chain.return_value.return_value = {
            "answer": "Test",
            "docs": [passage("guide.pdf", 0)],
        }
        self.assertEqual(get_astro_answer("Cześć!")["sources"], [])
        self.assertTrue(get_astro_answer("Cześć, czym jest satelita?")["sources"])
        self.assertTrue(get_astro_answer("A koszty?")["sources"])

    def test_previous_sources_survive_reruns_and_history_excludes_current_turn(self):
        chain = Mock(side_effect=[
            {"answer": "First <b>answer</b>", "docs": [passage("A&B.pdf", 30)]},
            {"answer": "Second answer", "docs": [passage("other.pdf", 0)]},
        ])
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with patch("src.brain.get_rag_chain", return_value=chain):
            app = AppTest.from_file(str(app_path), default_timeout=10).run()
            app.chat_input[0].set_value("First <question>").run()
            app.chat_input[0].set_value("Next question").run()
            app.run()

        self.assertFalse(app.exception)
        self.assertEqual(chain.call_count, 2)
        self.assertEqual(chain.call_args_list[0].args[0]["chat_history"], "")
        history = chain.call_args.args[0]["chat_history"]
        self.assertIn("First <question>", history)
        self.assertNotIn("Next question", history)
        self.assertEqual(len(app.expander), 2)
        html = "".join(el.proto.body for el in app.get("html"))
        for fragment in ("&lt;question&gt;", "&lt;b&gt;", "A&amp;B.pdf", "str. 31", "other.pdf"):
            self.assertIn(fragment, html)
