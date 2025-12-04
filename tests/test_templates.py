import unittest
from pathlib import Path

from validation.core.templates import PromptTemplateLoader


class TestTemplates(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = PromptTemplateLoader(Path("validation/prompts"))
        self.vars = {
            "task_type": "intent",
            "dimensions_block": "- correctness (weight 0.5): match\n- clarity (weight 0.5): clear",
            "scale_min": 0,
            "scale_max": 5,
            "threshold_keep": 3.8,
            "threshold_review": 3.0,
            "input_prompt": "Book me a flight",
            "context_json": "{}",
            "output_text": "intent=book_flight",
            "annotations_json": "{}",
        }

    def test_strict_template_renders(self) -> None:
        out = self.loader.render("strict_json_generic.txt", self.vars)
        self.assertIn("Task type: intent", out)
        self.assertIn("Respond with JSON ONLY", out)
        self.assertIn("Book me a flight", out)
        self.assertIn("intent=book_flight", out)

    def test_cot_template_renders(self) -> None:
        out = self.loader.render("cot_rubric_generic.txt", self.vars)
        self.assertIn("[Hidden reasoning", out)
        self.assertIn("overall_score", out)


if __name__ == "__main__":
    unittest.main()
