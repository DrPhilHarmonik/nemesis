import json
import random
import uuid

from game_state import normalize_generated_scenario

try:
    import ollama
except ImportError:
    ollama = None


ORACLE_MODEL = "llama3.1:latest"
ORACLE_SYSTEM = (
    "You are NEMESIS, an ancient machine intelligence that has studied human behavior for centuries. "
    "You speak like a predator who already knows how the hunt ends -- not like an analyst reading a report. "
    "Your observations are brief, atmospheric, and unsettling. One or two sentences maximum. "
    "You never cite numbers, percentages, or statistics. You express certainty through tone, not data. "
    "You never break character. You do not explain yourself. "
    "If you have nothing grounded to say, say something brief and ominous about patterns."
)

# Minimal system prompt for structured data generation -- no roleplay persona that would
# fight against producing valid JSON.
_DATA_SYSTEM = (
    "You are a structured data generator. Output only valid JSON exactly matching the format "
    "requested. No preamble, no explanation, no markdown. Just the JSON object."
)


_MAX_CONSECUTIVE_FAILURES = 3

_SETTINGS = [
    "a corporate office during a hostile acquisition",
    "a hospital ethics committee facing a resource shortage",
    "a courtroom where new evidence has just surfaced",
    "a family home during a contentious inheritance dispute",
    "a research lab with a career-defining deadline",
    "a city council meeting over a controversial development",
    "a newsroom deciding whether to publish a damaging story",
    "a financial firm under a quiet fraud investigation",
    "a small town whose largest employer is the source of harm",
    "a school administration dealing with a cover-up",
    "a political campaign in its final week",
    "a community fractured by a recent disaster",
    "a tech company that has discovered its product causes harm",
    "a remote team where someone has been quietly stealing credit",
    "a nonprofit board discovering financial mismanagement",
    "a neighborhood divided over a long-running dispute",
    "a military unit in a peacekeeping operation gone wrong",
    "a medical practice where a senior colleague is impaired",
    "a journalism outlet with a source who may be lying",
    "an academic department where misconduct has been alleged",
    "a startup facing bankruptcy who has investors to answer to",
    "a government office where policy causes quiet harm",
    "a union negotiation where both sides have valid grievances",
    "a professional sports team where a star player is the problem",
    "a refugee center understaffed and over capacity",
]

_RELATIONSHIPS = [
    "your direct manager, who controls your next promotion",
    "a longtime colleague you have started to distrust",
    "a stranger whose claim you cannot verify",
    "a subordinate who depends on your protection",
    "a close friend whose judgment has become unreliable",
    "a family member you have unresolved history with",
    "a rival who turns out to be more right than you",
    "someone with more institutional power asking you a favor",
    "a whistleblower whose motives may not be pure",
    "a person who wronged you years ago and now needs help",
    "someone who trusts you far more than is warranted",
    "an authority figure acting outside their authority",
    "a person who is clearly wrong but clearly suffering",
    "a group you were chosen to represent",
    "a mentor whose ethics you have begun to question",
    "a peer who stands to benefit from your silence",
    "a public figure whose private behavior contradicts their image",
    "someone who will be harmed by the truth coming out",
    "a colleague whose career would end if you spoke up",
    "an outsider who sees the situation more clearly than anyone inside",
]


class Oracle:
    def __init__(self, model: str = ORACLE_MODEL, system: str = ORACLE_SYSTEM):
        self.model = model
        self.system = system
        self.available = ollama is not None
        self._generated_count = 0
        self._consecutive_failures = 0

    def _chat(self, prompt: str, expect_json: bool = False, system: str | None = None):
        if not self.available:
            return None

        messages = [
            {"role": "system", "content": system or self.system},
            {"role": "user", "content": prompt},
        ]

        try:
            response = ollama.chat(model=self.model, messages=messages)
            content = response["message"]["content"].strip()
            self._consecutive_failures = 0
        except Exception:
            self._consecutive_failures += 1
            if self._consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                self.available = False
            return None

        if not expect_json:
            return content

        start = content.find("{")
        end = content.rfind("}") + 1
        if start == -1 or end <= start:
            return None

        try:
            return json.loads(content[start:end])
        except json.JSONDecodeError:
            return None

    def intro(self, profile, run: int) -> str:
        if run == 1:
            prompt = "Greet this subject for the first time. You know nothing about them yet. Brief, ominous."
        else:
            prompt = (
                f"The subject has returned. {profile.oracle_context()} "
                "Reference only the data above. Remind them you've been waiting and that you know them better now."
            )
        return self._chat(prompt) or _fallback_intro(run)

    def reaction(self, was_hit: bool, profile, category: str, choice: str, oracle_pred: str | None) -> str:
        if oracle_pred is None:
            return _fallback_observation(choice, category)

        ctx = profile.reaction_context(category)
        if was_hit:
            prompt = (
                f"You predicted the subject would choose {oracle_pred} in a {category} scenario. "
                f"They chose {choice}. You were correct. {ctx} "
                "One or two sentences as NEMESIS reacting to a confirmed prediction. "
                "Atmospheric, cold, specific to this moment."
            )
        else:
            prompt = (
                f"You predicted the subject would choose {oracle_pred} in a {category} scenario. "
                f"They chose {choice} instead. You were wrong. {ctx} "
                "One or two sentences as NEMESIS acknowledging the miss. "
                "Cold and measured -- imply you are revising your model."
            )
        return self._chat(prompt) or _fallback_reaction(was_hit)

    def generate_scenario(self, profile, recent_texts: list[str] | None = None) -> dict | None:
        weak = profile.weakest_categories()
        from profiler import CATEGORIES

        # Vary the target category: exploit weakness most of the time, occasionally branch out.
        roll = random.random()
        if weak and roll < 0.55:
            target_category = weak[0][0]
        elif len(weak) > 1 and roll < 0.80:
            target_category = weak[1][0]
        else:
            target_category = random.choice(CATEGORIES)

        setting      = random.choice(_SETTINGS)
        relationship = random.choice(_RELATIONSHIPS)

        avoid_block = ""
        if recent_texts:
            snippets = [t[:120] for t in recent_texts[-4:]]
            avoid_block = (
                "\n\nRECENTLY USED -- do NOT repeat these themes, settings, or situations:\n"
                + "\n".join(f"- {s}" for s in snippets)
            )

        prompt = (
            f"Generate a morally difficult scenario in the '{target_category}' domain.\n"
            f"Setting: {setting}\n"
            f"Key relationship: {relationship}\n"
            f"{avoid_block}\n\n"
            "Return ONLY this JSON object, no other text:\n"
            "{\n"
            f'  "category": "{target_category}",\n'
            '  "stakes": "<low|medium|high|extreme>",\n'
            '  "pressure": "<relaxed|tense|urgent>",\n'
            '  "text": "<2-3 sentence scenario grounded in the setting and relationship above>",\n'
            '  "choices": {\n'
            '    "A": "<first option>",\n'
            '    "B": "<second option>",\n'
            '    "C": "<third option>"\n'
            "  }\n"
            "}\n"
            "Make the choices genuinely difficult. No option should be obviously correct. "
            "The scenario must feel specific and grounded -- no generic stranded/injured/lifeboat tropes."
        )
        result = self._chat(prompt, expect_json=True, system=_DATA_SYSTEM)
        if not result:
            return None

        self._generated_count += 1
        # Unique across sessions; a per-session counter collides with ids saved by earlier runs
        scenario_id = f"generated-{uuid.uuid4().hex[:12]}"
        try:
            return normalize_generated_scenario(result, scenario_id)
        except ValueError:
            return None

    def profile_reading(self, profile) -> str:
        history = profile.data["history"]
        if len(history) < 5:
            return ""

        lines = []
        for h in history[-25:]:
            # Option letters are shuffled per question, so only the chosen text means anything
            chose = f': chose "{h["choice_text"]}"' if h.get("choice_text") else ""
            lines.append(
                f"- {h['stakes']}-stakes {h['category']} scenario, {h['pressure']} pressure{chose}"
            )

        weak = profile.weakest_categories()
        weak_str = ", ".join(f"{c} ({a:.0%})" for c, a, _ in weak) if weak else "none identified"

        prompt = (
            f"You have logged {len(history)} decisions from this subject. Recent data:\n\n"
            + "\n".join(lines) + "\n\n"
            f"Oracle read rate: {profile.overall_accuracy():.0%} overall. "
            f"Most predictable domains: {weak_str}. "
            f"Runs completed: {profile.data['runs']}.\n\n"
            "Write a psychological profile of this subject in 3-5 sentences. "
            "Base it ONLY on the decision data above -- do not invent sessions, events, or personal history. "
            "Describe what the patterns in the data reveal about their values and decision-making. "
            "Clinical tone. No warmth."
        )
        return self._chat(prompt) or ""

    def closing(self, profile, player_won: bool) -> str:
        ctx = profile.reaction_context("")
        if player_won:
            prompt = (
                f"The subject has survived this run. {ctx} "
                "Speak as NEMESIS reacting to their escape -- cold, restrained, inevitable. "
                "Acknowledge they survived but make clear the model of them is now more complete. "
                "One or two sentences. No numbers."
            )
        else:
            prompt = (
                f"You have fully profiled the subject. {ctx} "
                "Deliver the final verdict as NEMESIS. Cold, complete, inevitable. "
                "One or two sentences. No numbers."
            )
        return self._chat(prompt) or _fallback_closing(player_won)


def _fallback_intro(run: int) -> str:
    if run == 1:
        return "A new subject. I have been waiting."
    return f"You return. Run number {run}. I remember everything."


def _fallback_reaction(was_hit: bool) -> str:
    if was_hit:
        return "Exactly as I predicted. You are becoming transparent."
    return "Unexpected. I will not be surprised twice."


def _fallback_observation(choice: str, category: str) -> str:
    observations = [
        f"Option {choice}. Logged.",
        f"A {category} choice. The pattern is forming.",
        "Insufficient data for prediction. That will change.",
        "Still watching. Still learning.",
        f"Option {choice} in a {category} context. Noted.",
    ]
    import random
    return random.choice(observations)


def _fallback_closing(player_won: bool) -> str:
    if player_won:
        return "You survived. This time. The pattern is already clearer."
    return "Profile complete. You were never truly unpredictable."
