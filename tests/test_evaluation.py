import unittest

from src.evaluation import extract_prediction, normalize_label, summarize_predictions


class EvaluationTests(unittest.TestCase):
    def test_normalize_labels(self):
        self.assertEqual(normalize_label("copa", "Choice 2"), "choice2")
        self.assertEqual(normalize_label("ecqa", "b"), "B")
        self.assertEqual(normalize_label("cladder", "YES"), "yes")
        self.assertIsNone(normalize_label("cladder", "maybe"))

    def test_explicit_final_answer_wins(self):
        output = "Choice 1 looks tempting.\nFinal answer: choice2"
        self.assertEqual(extract_prediction("copa", output), "choice2")

    def test_extract_ecqa_and_cladder(self):
        self.assertEqual(extract_prediction("ecqa", "Reasoning.\nFinal answer: D"), "D")
        self.assertEqual(extract_prediction("cladder", "Final answer: no"), "no")

    def test_declared_answer_fallbacks(self):
        self.assertEqual(extract_prediction("ecqa", "The best answer is B."), "B")
        self.assertEqual(
            extract_prediction("copa", "The correct choice is option 1."), "choice1"
        )
        self.assertEqual(
            extract_prediction("cladder", "The correct answer is yes."), "yes"
        )

    def test_summary(self):
        metrics = summarize_predictions(
            [
                {"dataset": "copa", "correct": True, "prediction": "choice1"},
                {"dataset": "copa", "correct": False, "prediction": None},
            ]
        )
        self.assertEqual(metrics["copa"]["accuracy"], 0.5)
        self.assertEqual(metrics["copa"]["parse_rate"], 0.5)
        self.assertEqual(metrics["overall_macro"]["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
