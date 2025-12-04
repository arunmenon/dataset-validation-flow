import unittest
from pathlib import Path

from validation.core.config_loader import ConfigLoader


class TestConfigLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.datasets_path = Path("config/datasets.yaml")
        self.rubrics_dir = Path("config/rubrics")
        self.loader = ConfigLoader(self.datasets_path, self.rubrics_dir)

    def test_load_dataset(self) -> None:
        cfg = self.loader.get_dataset("intent_v1")
        self.assertEqual(cfg.task_type, "intent")
        self.assertIn("rubric_llm", cfg.validators)
        self.assertEqual(cfg.judge_persona, "strict_intent")

    def test_load_rubric(self) -> None:
        rubric = self.loader.get_rubric("qa")
        self.assertEqual(rubric.task_type, "qa")
        self.assertIn("correctness", rubric.dimensions)
        self.assertGreater(rubric.thresholds.keep_min, rubric.thresholds.review_min)


if __name__ == "__main__":
    unittest.main()
