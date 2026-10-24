import random
import tempfile
import unittest
from pathlib import Path

from game_state import (
    load_base_scenarios,
    normalize_generated_scenario,
    pick_scenario,
    shuffle_choices,
    validate_scenario,
)
from profiler import PlayerProfile


class OfflineOracle:
    available = False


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


class ShuffleChoicesTests(unittest.TestCase):
    scenario = {
        "id": "s01",
        "category": "survival",
        "stakes": "high",
        "pressure": "urgent",
        "text": "A difficult choice.",
        "choices": {"A": "One", "B": "Two", "C": "Three"},
    }

    def test_letters_stay_in_order_while_text_moves(self):
        rng = random.Random(3)
        orders = set()
        for _ in range(30):
            shuffled, display_map = shuffle_choices(self.scenario, rng)
            self.assertEqual(list(shuffled["choices"]), ["A", "B", "C"])
            orders.add(tuple(shuffled["choices"].values()))
        self.assertGreater(len(orders), 1)

    def test_display_map_points_at_the_text_shown(self):
        rng = random.Random(5)
        for _ in range(30):
            shuffled, display_map = shuffle_choices(self.scenario, rng)
            self.assertEqual(sorted(display_map.values()), ["A", "B", "C"])
            for letter, text in shuffled["choices"].items():
                self.assertEqual(self.scenario["choices"][display_map[letter]], text)

    def test_original_scenario_is_not_mutated(self):
        shuffle_choices(self.scenario, random.Random(1))
        self.assertEqual(self.scenario["choices"], {"A": "One", "B": "Two", "C": "Three"})


class PickScenarioTests(unittest.TestCase):
    def make_profile(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        return PlayerProfile(data_dir=Path(tmpdir.name))

    def play_run(self, base, profile, questions=15):
        last_run = profile.last_run_scenario_ids()
        used = set()
        seen = []
        for q_num in range(1, questions + 1):
            scenario = pick_scenario(base, used, profile, q_num, OfflineOracle(), avoid_ids=last_run)
            used.add(scenario["id"])
            seen.append(scenario["id"])
            profile.save_run_scenarios(used)
        return seen

    def test_no_repeats_within_a_run_across_many_runs(self):
        random.seed(11)
        base = load_base_scenarios()
        profile = self.make_profile()
        for _ in range(5):
            seen = self.play_run(base, profile)
            self.assertEqual(len(seen), len(set(seen)))

    def test_saved_scenarios_are_only_the_last_run(self):
        random.seed(12)
        base = load_base_scenarios()
        profile = self.make_profile()
        self.play_run(base, profile)
        seen = self.play_run(base, profile)
        self.assertEqual(profile.last_run_scenario_ids(), set(seen))

    def test_last_run_scenarios_are_avoided_while_fresh_ones_remain(self):
        random.seed(13)
        base = load_base_scenarios()
        profile = self.make_profile()
        first = set(self.play_run(base, profile))
        fresh_count = len(base) - len(first)
        second = self.play_run(base, profile)
        self.assertTrue(first.isdisjoint(second[:fresh_count]))


if __name__ == "__main__":
    unittest.main()
