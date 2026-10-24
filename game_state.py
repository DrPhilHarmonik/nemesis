import json
import random
from pathlib import Path

WIN_QUESTIONS = 15
ORACLE_WIN_RECENT = 8
ORACLE_WIN_THRESH = 0.75

VALID_CATEGORIES = {"survival", "social", "moral", "tactical", "resource", "identity"}
VALID_STAKES = {"low", "medium", "high", "extreme"}
VALID_PRESSURE = {"relaxed", "tense", "urgent"}
VALID_CHOICES = ("A", "B", "C")

SCENARIOS_FILE = Path(__file__).parent / "scenarios.json"


def _is_non_empty_string(value):
    return isinstance(value, str) and bool(value.strip())


def validate_scenario(scenario: dict) -> dict:
    if not isinstance(scenario, dict):
        raise ValueError("Scenario must be an object.")

    required_keys = {"id", "category", "stakes", "pressure", "text", "choices"}
    missing = required_keys - scenario.keys()
    if missing:
        raise ValueError(f"Scenario missing fields: {sorted(missing)}")

    if not _is_non_empty_string(scenario["id"]):
        raise ValueError("Scenario id must be a non-empty string.")
    if scenario["category"] not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category: {scenario['category']}")
    if scenario["stakes"] not in VALID_STAKES:
        raise ValueError(f"Invalid stakes: {scenario['stakes']}")
    if scenario["pressure"] not in VALID_PRESSURE:
        raise ValueError(f"Invalid pressure: {scenario['pressure']}")
    if not _is_non_empty_string(scenario["text"]):
        raise ValueError("Scenario text must be non-empty.")

    choices = scenario["choices"]
    if not isinstance(choices, dict):
        raise ValueError("Scenario choices must be an object.")

    extra_choice_keys = set(choices) - set(VALID_CHOICES)
    missing_choice_keys = set(VALID_CHOICES) - set(choices)
    if extra_choice_keys or missing_choice_keys:
        raise ValueError("Scenario choices must contain exactly A, B, and C.")

    for key in VALID_CHOICES:
        if not _is_non_empty_string(choices[key]):
            raise ValueError(f"Choice {key} must be a non-empty string.")

    return scenario


def normalize_generated_scenario(scenario: dict, scenario_id: str) -> dict:
    normalized = dict(scenario)
    normalized["id"] = scenario_id
    return validate_scenario(normalized)


def load_base_scenarios(path: Path = SCENARIOS_FILE) -> list[dict]:
    scenarios = json.loads(path.read_text())
    if not isinstance(scenarios, list):
        raise ValueError("Scenario file must contain a list.")
    return [validate_scenario(scenario) for scenario in scenarios]


def shuffle_choices(scenario: dict, rng=random) -> tuple[dict, dict]:
    """
    Shuffle which option text sits behind each letter, keeping the letters in A/B/C order
    on screen. Returns (display_scenario, display_map) where
    display_map[display_letter] = canonical_letter.
    """
    canonical = list(VALID_CHOICES)
    rng.shuffle(canonical)
    display_map = dict(zip(VALID_CHOICES, canonical))
    shuffled = dict(scenario)
    shuffled["choices"] = {
        letter: scenario["choices"][display_map[letter]] for letter in VALID_CHOICES
    }
    return shuffled, display_map


def pick_scenario(base: list[dict], used_ids: set[str], profile, q_num: int, oracle,
                  recent_texts: list[str] | None = None,
                  avoid_ids: set[str] | None = None) -> dict:
    """
    `used_ids` are scenarios already shown this run and are never repeated while any remain.
    `avoid_ids` (usually last run's scenarios) are skipped only while fresh ones exist.
    """
    avoid_ids = avoid_ids or set()
    has_prior_history = len(profile.data["history"]) >= 6
    gen_start = 2 if has_prior_history else 5
    gen_rate  = 0.75 if has_prior_history else 0.55

    if q_num >= gen_start and oracle.available and has_prior_history and random.random() < gen_rate:
        generated = oracle.generate_scenario(profile, recent_texts=recent_texts)
        if generated and generated["id"] not in used_ids:
            return generated

    available = [s for s in base if s["id"] not in used_ids and s["id"] not in avoid_ids]
    if not available:
        available = [s for s in base if s["id"] not in used_ids]
    if not available:
        available = base
    return random.choice(available)
