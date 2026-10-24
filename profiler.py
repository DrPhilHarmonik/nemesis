import json
from collections import Counter
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from game_state import ORACLE_WIN_THRESH

BASE_DIR = Path.home() / ".nemesis"
DATA_DIR = BASE_DIR  # default profile lives directly in BASE_DIR

CATEGORIES = ["survival", "social", "moral", "tactical", "resource", "identity"]
STAKES     = ["low", "medium", "high", "extreme"]
PRESSURE   = ["relaxed", "tense", "urgent"]
CHOICES    = ["A", "B", "C"]
_NO_PRIOR  = "none"


class PlayerProfile:
    def __init__(self, data_dir: Path | None = None):
        self._data_dir = Path(data_dir) if data_dir else DATA_DIR
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._pfile = self._data_dir / "profile.json"
        self.data = self._load_data()
        self.clf = self._build_model()
        self._trained = False
        self._retrain()

    # ── persistence ───────────────────────────────────────────────────────────

    def _load_data(self):
        if self._pfile.exists():
            data = json.loads(self._pfile.read_text())
            data.setdefault("wins", 0)
            data.setdefault("win_threshold", ORACLE_WIN_THRESH)
            data.setdefault("psychological_profile", "")
            data.setdefault("last_run_scenarios", [])
            return data
        return {
            "runs": 0,
            "total": 0,
            "oracle_hits": 0,
            "history": [],
            "best_survival": 0,
            "wins": 0,
            "win_threshold": ORACLE_WIN_THRESH,
            "psychological_profile": "",
            "last_run_scenarios": [],
        }

    def _save(self):
        self._pfile.write_text(json.dumps(self.data, indent=2))

    # ── model ─────────────────────────────────────────────────────────────────

    def _build_model(self):
        _choices_with_none = CHOICES + [_NO_PRIOR]
        _streak_values     = ["0", "1", "2", "3", "4"]
        encoder = OneHotEncoder(
            categories=[
                CATEGORIES,          # col 0: scenario category
                STAKES,              # col 1: scenario stakes
                PRESSURE,            # col 2: scenario pressure
                _choices_with_none,  # col 3: last choice overall
                _choices_with_none,  # col 4: last choice in this category
                _streak_values,      # col 5: consecutive same-choice streak
            ],
            handle_unknown="ignore",
        )
        preprocessor = ColumnTransformer(
            transformers=[("cat", encoder, [0, 1, 2, 3, 4, 5])]
        )
        return Pipeline([
            ("encode", preprocessor),
            ("model", LogisticRegression(max_iter=500, random_state=7)),
        ])

    def _feat(self, category: str, stakes: str, pressure: str, context: list) -> list:
        """
        Build a feature vector using only the history available at decision time.
        `context` is the slice of history before this decision.
        """
        last_choice = context[-1]["choice"] if context else _NO_PRIOR

        cat_ctx = [h for h in context if h["category"] == category]
        last_cat_choice = cat_ctx[-1]["choice"] if cat_ctx else _NO_PRIOR

        # Length of the current same-choice run (capped at 4)
        streak = 0
        if context:
            last = context[-1]["choice"]
            for h in reversed(context):
                if h["choice"] == last:
                    streak += 1
                else:
                    break
        streak = str(min(streak, 4))

        return [category, stakes, pressure, last_choice, last_cat_choice, streak]

    def _retrain(self):
        history = self.data["history"]
        if len(history) < 5:
            self._trained = False
            return

        y = [h["choice"] for h in history]
        if len(set(y)) < 2:
            self._trained = False
            return

        # Each training point only sees history that existed before that decision.
        X = [
            self._feat(h["category"], h["stakes"], h["pressure"], context=history[:i])
            for i, h in enumerate(history)
        ]
        try:
            self.clf.fit(X, y)
            self._trained = True
        except ValueError:
            self._trained = False

    # ── prediction ────────────────────────────────────────────────────────────

    def predict(self, category: str, stakes: str, pressure: str):
        history = self.data["history"]
        if len(history) < 6:
            return None, 0.0

        y = [h["choice"] for h in history]
        if len(set(y)) < 2:
            most = Counter(y).most_common(1)[0][0]
            return most, 0.58

        if not self._trained:
            self._retrain()
        if not self._trained:
            return None, 0.0

        feat = self._feat(category, stakes, pressure, context=history)
        try:
            pred  = self.clf.predict([feat])[0]
            proba = self.clf.predict_proba([feat])[0]
            return pred, float(max(proba))
        except ValueError:
            return None, 0.0

    # ── recording ─────────────────────────────────────────────────────────────

    def record(self, category, stakes, pressure, choice, oracle_pred, was_hit, choice_text=None):
        entry = {
            "category": category, "stakes": stakes, "pressure": pressure,
            "choice": choice, "oracle_pred": oracle_pred, "hit": was_hit,
        }
        # Canonical letters mean nothing to the player, so keep what they actually picked
        if choice_text:
            entry["choice_text"] = choice_text
        self.data["history"].append(entry)
        self.data["total"] += 1
        if was_hit:
            self.data["oracle_hits"] += 1
        self._save()
        self._retrain()

    # ── accuracy helpers ──────────────────────────────────────────────────────

    def recent_accuracy(self, n: int = 8) -> float:
        window = self.data["history"][-n:]
        if not window:
            return 0.0
        return sum(1 for h in window if h["hit"]) / len(window)

    def run_accuracy(self, run_start_idx: int, n: int = 8) -> float:
        """Accuracy over the last n questions of the current run only."""
        run_history = self.data["history"][run_start_idx:]
        window = run_history[-n:]
        if not window:
            return 0.0
        return sum(1 for h in window if h["hit"]) / len(window)

    def overall_accuracy(self) -> float:
        if not self.data["total"]:
            return 0.0
        return self.data["oracle_hits"] / self.data["total"]

    def weakest_categories(self, top: int = 3) -> list:
        stats = {}
        for h in self.data["history"]:
            cat = h["category"]
            stats.setdefault(cat, [0, 0])
            stats[cat][0] += 1
            if h["hit"]:
                stats[cat][1] += 1
        ranked = [
            (cat, vals[1] / vals[0], vals[0])
            for cat, vals in stats.items() if vals[0] > 0
        ]
        ranked.sort(key=lambda x: (-x[1], -x[2], x[0]))
        return ranked[:top]

    def dominant_choice(self) -> str:
        choices = [h["choice"] for h in self.data["history"]]
        if not choices:
            return "unknown"
        mc = Counter(choices).most_common(1)[0]
        pct = int(100 * mc[1] / len(choices))
        return f"option {mc[0]} ({pct}% of the time)"

    # ── scenario tracking ─────────────────────────────────────────────────────

    def last_run_scenario_ids(self) -> set:
        return set(self.data.get("last_run_scenarios", []))

    def save_run_scenarios(self, scenario_ids: set):
        self.data["last_run_scenarios"] = list(scenario_ids)
        self._save()

    # ── run lifecycle ─────────────────────────────────────────────────────────

    @property
    def win_threshold(self) -> float:
        return self.data["win_threshold"]

    def update_psychological_profile(self, text: str):
        self.data["psychological_profile"] = text
        self._save()

    def start_run(self):
        self.data["runs"] += 1
        self._save()

    def end_run(self, survival_score: int, player_won: bool = False):
        if survival_score > self.data["best_survival"]:
            self.data["best_survival"] = survival_score
        if player_won:
            self.data["wins"] += 1
            self.data["win_threshold"] = min(0.95, round(self.data["win_threshold"] + 0.05, 2))
        self._save()

    # ── LLM context strings ───────────────────────────────────────────────────

    def oracle_context(self) -> str:
        if self.data["total"] == 0:
            return "No data on this subject yet. They are an unknown quantity."
        weak = self.weakest_categories()
        weak_str = ", ".join(
            f"{cat} ({acc:.0%} read rate)" for cat, acc, _ in weak
        ) if weak else "none identified"
        return (
            f"Subject profile: Run #{self.data['runs']}. "
            f"Total decisions analyzed: {self.data['total']}. "
            f"Oracle read rate: {self.overall_accuracy():.0%} overall, "
            f"{self.recent_accuracy():.0%} recent. "
            f"Most predictable domains: {weak_str}."
        )

    def reaction_context(self, category: str) -> str:
        """Qualitative-only context -- no numbers for the LLM to anchor on."""
        if not self.data["total"]:
            return ""
        acc = self.overall_accuracy()
        if acc < 0.30:
            read_level = "still largely opaque"
        elif acc < 0.50:
            read_level = "becoming readable"
        elif acc < 0.70:
            read_level = "significantly profiled"
        else:
            read_level = "thoroughly profiled"

        recent = self.recent_accuracy()
        if recent > acc + 0.10:
            trend = "the read rate is accelerating"
        elif recent < acc - 0.10:
            trend = "the subject has been more resistant recently"
        else:
            trend = "the pattern is holding steady"

        weak = self.weakest_categories(top=1)
        cat_note = ""
        if weak and weak[0][0] == category:
            cat_note = " This domain is where the subject is most transparent."

        return f"Subject is {read_level}. {trend}.{cat_note}"
