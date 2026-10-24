import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import game
import ui
from game_state import WIN_QUESTIONS, shuffle_choices
from profiler import PlayerProfile


class FakeOracle:
    """Offline stand-in that records what the game asks NEMESIS to say."""

    available = False

    def __init__(self):
        self.reactions = []

    def intro(self, profile, run):
        return "intro"

    def reaction(self, was_hit, profile, category, choice, oracle_pred):
        self.reactions.append((choice, oracle_pred))
        return "reaction"

    def profile_reading(self, profile):
        return ""

    def closing(self, profile, player_won):
        return "closing"


class RunGameTests(unittest.TestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.data_dir = Path(tmpdir.name)
        ui.console.quiet = True
        self.addCleanup(setattr, ui.console, "quiet", False)

    def play(self, pick):
        """Run one game where the player always presses `pick`. Returns (oracle, display_maps)."""
        oracle = FakeOracle()
        display_maps = []

        def recording_shuffle(scenario):
            shuffled, display_map = shuffle_choices(scenario)
            display_maps.append(display_map)
            return shuffled, display_map

        def answer(prompt, **kwargs):
            return pick if "Your choice" in prompt else ""

        with mock.patch.object(game, "Oracle", return_value=oracle), \
             mock.patch.object(game, "shuffle_choices", side_effect=recording_shuffle), \
             mock.patch.object(game.Prompt, "ask", side_effect=answer), \
             mock.patch.object(ui.time, "sleep"):
            game.run_game(data_dir=self.data_dir)
        return oracle, display_maps

    def test_oracle_speaks_in_displayed_letters(self):
        random.seed(21)
        for _ in range(3):  # later runs have enough history for predictions
            oracle, display_maps = self.play("B")
            self.assertTrue(all(choice == "B" for choice, _ in oracle.reactions))
            history = PlayerProfile(data_dir=self.data_dir).data["history"][-len(display_maps):]
            for (choice, spoken_pred), display_map, entry in zip(oracle.reactions, display_maps, history):
                self.assertEqual(entry["choice"], display_map["B"])
                if entry["oracle_pred"] is None:
                    self.assertIsNone(spoken_pred)
                else:
                    self.assertEqual(display_map[spoken_pred], entry["oracle_pred"])

    def test_run_records_every_question_with_choice_text(self):
        random.seed(22)
        oracle, display_maps = self.play("A")
        history = PlayerProfile(data_dir=self.data_dir).data["history"]
        self.assertEqual(len(history), len(display_maps))
        self.assertTrue(all(h.get("choice_text") for h in history))

    def test_survival_only_counts_beaten_predictions(self):
        random.seed(23)
        self.play("C")
        data = PlayerProfile(data_dir=self.data_dir).data
        beaten = sum(1 for h in data["history"] if h["oracle_pred"] is not None and not h["hit"])
        self.assertEqual(data["best_survival"], beaten)
        self.assertLess(beaten, WIN_QUESTIONS)  # first questions have no prediction to beat


if __name__ == "__main__":
    unittest.main()
