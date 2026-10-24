import tempfile
import unittest
from pathlib import Path
from unittest import mock

from oracle import Oracle
from profiler import PlayerProfile


GENERATED = {
    "category": "moral",
    "stakes": "high",
    "pressure": "tense",
    "text": "A difficult choice.",
    "choices": {"A": "One", "B": "Two", "C": "Three"},
}


class OracleTests(unittest.TestCase):
    def make_profile(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        return PlayerProfile(data_dir=Path(tmpdir.name))

    def test_generated_ids_do_not_collide_across_sessions(self):
        profile = self.make_profile()
        ids = []
        for _ in range(2):  # each Oracle instance stands in for a new session
            oracle = Oracle()
            with mock.patch.object(oracle, "_chat", return_value=dict(GENERATED)):
                ids.extend(oracle.generate_scenario(profile)["id"] for _ in range(3))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(i.startswith("generated-") for i in ids))

    def test_profile_reading_uses_choice_text_not_letters(self):
        profile = self.make_profile()
        for _ in range(5):
            profile.record("social", "medium", "tense", "C", None, False, choice_text="Stay out of it")
        oracle = Oracle()
        with mock.patch.object(oracle, "_chat", return_value="reading") as chat:
            oracle.profile_reading(profile)
        prompt = chat.call_args[0][0]
        self.assertIn('chose "Stay out of it"', prompt)
        self.assertNotIn("chose C", prompt)
        self.assertNotIn("option C", prompt)


if __name__ == "__main__":
    unittest.main()
