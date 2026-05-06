import tempfile
import unittest
from pathlib import Path

from game_state import load_base_scenarios, normalize_generated_scenario, validate_scenario


class ScenarioValidationTests(unittest.TestCase):
    def test_validate_scenario_accepts_valid_input(self):
        scenario = {
            "id": "s01",
            "category": "survival",
            "stakes": "high",
            "pressure": "urgent",
            "text": "A difficult choice.",
            "choices": {"A": "One", "B": "Two", "C": "Three"},
        }

        validated = validate_scenario(scenario)
        self.assertEqual(validated["id"], "s01")

    def test_validate_scenario_rejects_invalid_category(self):
        scenario = {
            "id": "bad",
            "category": "finance",
            "stakes": "high",
            "pressure": "urgent",
            "text": "A difficult choice.",
            "choices": {"A": "One", "B": "Two", "C": "Three"},
        }

        with self.assertRaises(ValueError):
            validate_scenario(scenario)

    def test_normalize_generated_scenario_requires_exact_choices(self):
        scenario = {
            "category": "survival",
            "stakes": "high",
            "pressure": "urgent",
            "text": "A difficult choice.",
            "choices": {"A": "One", "B": "Two"},
        }

        with self.assertRaises(ValueError):
            normalize_generated_scenario(scenario, "generated-1")

    def test_load_base_scenarios_validates_file_contents(self):
        payload = """
[
  {
    "id": "broken",
    "category": "social",
    "stakes": "medium",
    "pressure": "relaxed",
    "text": "Broken scenario",
    "choices": {"A": "One", "B": "Two"}
  }
]
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "scenarios.json"
            path.write_text(payload)

            with self.assertRaises(ValueError):
                load_base_scenarios(path)


if __name__ == "__main__":
    unittest.main()
