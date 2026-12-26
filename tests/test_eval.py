import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.eval import extract_json_from_text, run_evaluation


class OfflineJudge(FakeListChatModel):
    model_name: str = "offline-judge"


class EvaluationTests(unittest.TestCase):
    def test_valid_low_score_is_preserved(self):
        result = extract_json_from_text('~~~json\n{"score":1,"reason":"unsupported"}\n~~~')
        self.assertEqual(result["score"], 1)

    def test_unusable_judge_output_is_rejected(self):
        for text in [
            "no JSON",
            '{"score": 4,}',
            '{"score": 6, "reason": "out of range"}',
            '{"score": true, "reason": "wrong type"}',
            '{"score": 3}',
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                extract_json_from_text(text)

    def evaluate(self, responses):
        judge = OfflineJudge(responses=responses)
        output = io.StringIO()
        with (
            patch("src.eval.get_judge", return_value=judge),
            patch("src.eval.get_rag_chain") as chain,
            redirect_stdout(output),
        ):
            chain.return_value.return_value = {"answer": "Test", "context": "Text"}
            results = run_evaluation()
        return results, output.getvalue()

    def test_off_topic_metric_is_reported_separately(self):
        pair = ['{"score": 5, "reason": "ok"}', '{"score": 3, "reason": "partial"}']
        off_topic = ['{"score": 1, "reason": "missed", "in_domain": false}']
        means, report = self.evaluate(pair * 4 + (pair + off_topic) * 2)
        self.assertEqual(means["overall"], 4)
        self.assertEqual(means["out_of_domain"], 1)
        self.assertIn("offline-judge", report)
        self.assertIn("(2/2)", report)

    def test_incomplete_run_omits_overall_score(self):
        means, report = self.evaluate(["invalid"] + ['{"score": 4, "reason": "ok"}'] * 12)
        self.assertEqual(means["faithfulness"], 4)
        self.assertIn("(5/6)", report)
        self.assertIsNone(means["overall"])
