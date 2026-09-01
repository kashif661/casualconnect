import sys
import types
import unittest
from unittest.mock import patch


datasets_stub = types.ModuleType("datasets")
datasets_stub.load_dataset = lambda *args, **kwargs: None
sys.modules.setdefault("datasets", datasets_stub)

from src.datasets.cladder import load_cladder
from src.datasets.ecqa import _get_choices, _get_explanation, _get_gold_choice


class DatasetParsingTests(unittest.TestCase):
    def test_tasksource_ecqa_fields(self):
        example = {
            "q_op1": "wrong",
            "q_op2": "correct answer",
            "q_op3": "wrong three",
            "q_op4": "wrong four",
            "q_op5": "wrong five",
            "q_ans": "correct answer",
            "taskB": "This is the free-flow explanation.",
        }
        choices = _get_choices(example)
        self.assertEqual(_get_gold_choice(example, choices), "B")
        self.assertEqual(
            _get_explanation(example), "This is the free-flow explanation."
        )

    def test_complete_cladder_record(self):
        row = {
            "id": 1,
            "prompt": "World description and question?",
            "label": "yes",
            "reasoning": "A causal calculation.",
            "story_id": "story",
            "graph_id": "chain",
            "rung": 2,
            "query_type": "ate",
        }
        with patch("src.datasets.cladder._load_cladder_hf", return_value=([row], "official")):
            parsed = load_cladder("all")[0]
        self.assertIn("World description", parsed["query"])
        self.assertEqual(parsed["gold_answer"], "yes")
        self.assertEqual(parsed["gold_explanation"], "A causal calculation.")
        self.assertEqual(parsed["group_id"], "story::chain")


if __name__ == "__main__":
    unittest.main()
