import tempfile
import unittest
from pathlib import Path

from profiler import PlayerProfile


class PlayerProfileTests(unittest.TestCase):
    def make_profile(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        return PlayerProfile(data_dir=Path(tmpdir.name))

    def seed_history(self, profile):
        samples = [
            ("survival", "high", "urgent", "A", "A", True),
            ("social", "medium", "tense", "B", "A", False),
            ("moral", "high", "tense", "B", "B", True),
            ("tactical", "medium", "urgent", "C", "B", False),
            ("resource", "medium", "relaxed", "A", "A", True),
            ("identity", "high", "tense", "B", "C", False),
        ]
        for sample in samples:
            profile.record(*sample)

    def test_predict_returns_none_with_insufficient_history(self):
        profile = self.make_profile()
        pred, confidence = profile.predict("survival", "high", "urgent")
        self.assertIsNone(pred)
        self.assertEqual(confidence, 0.0)

    def test_predict_returns_choice_after_training(self):
        profile = self.make_profile()
        self.seed_history(profile)

        pred, confidence = profile.predict("survival", "high", "urgent")

        self.assertIn(pred, {"A", "B", "C"})
        self.assertGreater(confidence, 0.0)

    def test_recent_accuracy_uses_requested_window(self):
        profile = self.make_profile()
        self.seed_history(profile)

        self.assertEqual(profile.recent_accuracy(3), 1 / 3)
        self.assertEqual(profile.recent_accuracy(6), 0.5)

    def test_profile_reloads_and_retrains_from_json(self):
        profile = self.make_profile()
        self.seed_history(profile)
        profile.start_run()

        reloaded = PlayerProfile(data_dir=profile._data_dir)
        self.assertEqual(reloaded.data["total"], 6)
        pred, confidence = reloaded.predict("social", "medium", "tense")
        self.assertIn(pred, {"A", "B", "C"})
        self.assertGreaterEqual(confidence, 0.0)

    def test_run_accuracy_scoped_to_current_run(self):
        profile = self.make_profile()
        self.seed_history(profile)           # 6 entries, 3 hits
        run_start = len(profile.data["history"])

        # Add 8 run-specific entries: 6 hits, 2 misses
        for choice, pred, hit in [
            ("A","A",True),("B","B",True),("C","C",True),
            ("A","B",False),("B","B",True),("C","C",True),
            ("A","A",True),("B","C",False),
        ]:
            profile.record("moral", "high", "tense", choice, pred, hit)

        self.assertAlmostEqual(profile.run_accuracy(run_start, 8), 6/8)
        # recent_accuracy(10) spans the run boundary (8 new + 2 pre-run entries);
        # run_accuracy stays scoped -- they must differ.
        self.assertAlmostEqual(profile.recent_accuracy(10), 7/10)
        self.assertNotAlmostEqual(profile.run_accuracy(run_start, 8), profile.recent_accuracy(10))

    def test_run_accuracy_returns_zero_with_no_run_history(self):
        profile = self.make_profile()
        self.seed_history(profile)
        run_start = len(profile.data["history"])
        self.assertEqual(profile.run_accuracy(run_start), 0.0)

    def test_win_threshold_ratchets_on_player_win(self):
        profile = self.make_profile()
        self.assertAlmostEqual(profile.win_threshold, 0.75)
        profile.end_run(10, player_won=True)
        self.assertAlmostEqual(profile.win_threshold, 0.80)
        profile.end_run(10, player_won=True)
        self.assertAlmostEqual(profile.win_threshold, 0.85)

    def test_win_threshold_unchanged_on_loss(self):
        profile = self.make_profile()
        profile.end_run(5, player_won=False)
        self.assertAlmostEqual(profile.win_threshold, 0.75)

    def test_win_threshold_caps_at_0_95(self):
        profile = self.make_profile()
        for _ in range(10):
            profile.end_run(10, player_won=True)
        self.assertAlmostEqual(profile.win_threshold, 0.95)

    def test_psychological_profile_persists(self):
        profile = self.make_profile()
        profile.update_psychological_profile("Subject is highly predictable under pressure.")
        reloaded = PlayerProfile(data_dir=profile._data_dir)
        self.assertEqual(reloaded.data["psychological_profile"], "Subject is highly predictable under pressure.")

    def test_wins_counter_increments_correctly(self):
        profile = self.make_profile()
        self.assertEqual(profile.data["wins"], 0)
        profile.end_run(12, player_won=True)
        profile.end_run(8, player_won=False)
        profile.end_run(14, player_won=True)
        self.assertEqual(profile.data["wins"], 2)

    def test_record_keeps_choice_text_when_given(self):
        profile = self.make_profile()
        profile.record("social", "medium", "tense", "C", None, False, choice_text="Stay out of it")
        profile.record("social", "medium", "tense", "A", None, False)
        reloaded = PlayerProfile(data_dir=profile._data_dir)
        self.assertEqual(reloaded.data["history"][0]["choice_text"], "Stay out of it")
        self.assertNotIn("choice_text", reloaded.data["history"][1])

    def test_oracle_context_does_not_quote_option_letters(self):
        profile = self.make_profile()
        self.seed_history(profile)
        self.assertNotIn("option", profile.oracle_context().lower())

if __name__ == "__main__":
    unittest.main()
