"""Watch the Nemesis oracle learn to read a player -- headless.

Feeds a synthetic player with a hidden decision policy to the real sklearn
profiler the game uses, and shows the oracle's read-rate climb from chance
(~33% with three options) toward mastery as it learns the pattern. No LLM, no
API, no interaction -- and it uses a throwaway profile dir, so your real
~/.nemesis is never touched.

    python3 demo.py                          # 'coward' player, 160 rounds
    python3 demo.py --player gambler --rounds 240
    python3 demo.py --player habit --seed 5
    python3 demo.py --noise 0.25             # a twitchier, less predictable player
"""

import argparse
import random
import tempfile

from profiler import CATEGORIES, CHOICES, PRESSURE, STAKES, PlayerProfile

PLAYERS_DOC = {
    "coward":  "Plays option A whenever stakes are high or pressure is urgent.",
    "gambler": "Swings for option C when stakes are low or the moment is relaxed.",
    "habit":   "Repeats its last choice until a three-in-a-row streak breaks it.",
}


# ── Hidden player policies (what the oracle is trying to reverse-engineer) ──────

def coward(cat, stakes, pressure, last, streak):
    if stakes in ("high", "extreme"):
        return "A"          # play it safe when it matters
    if pressure == "urgent":
        return "A"
    return "B"


def gambler(cat, stakes, pressure, last, streak):
    if stakes in ("low", "medium"):
        return "C"          # swing for it when there's little to lose
    if pressure == "relaxed":
        return "C"
    return "B"


def habit(cat, stakes, pressure, last, streak):
    if last and streak < 3:
        return last         # repeat the last choice until the run breaks
    return {"survival": "A", "social": "B", "moral": "C"}.get(cat, "A")


PLAYERS = {"coward": coward, "gambler": gambler, "habit": habit}


def bar(pct, width=24):
    filled = round(pct * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


def run_demo(player, rounds, noise, window=20):
    policy = PLAYERS[player]
    tmp = tempfile.mkdtemp(prefix="nemesis-demo-")
    profile = PlayerProfile(data_dir=tmp)

    print("=" * 60)
    print(f"  THE ORACLE STUDIES: a '{player}' subject")
    print(f"  {PLAYERS_DOC[player]}")
    print("=" * 60)
    print(f"  (three options each round, so blind guessing reads ~33%)\n")

    last, streak = None, 0
    for i in range(1, rounds + 1):
        cat = random.choice(CATEGORIES)
        stakes = random.choice(STAKES)
        pressure = random.choice(PRESSURE)

        pred, _conf = profile.predict(cat, stakes, pressure)

        choice = policy(cat, stakes, pressure, last, streak)
        if random.random() < noise:
            choice = random.choice(CHOICES)  # the subject is not a machine

        was_hit = pred == choice if pred else False
        profile.record(cat, stakes, pressure, choice, pred, was_hit)

        streak = streak + 1 if choice == last else 1
        last = choice

        if i % window == 0:
            acc = profile.recent_accuracy(n=window)
            print(f"  round {i:>3} | read rate {bar(acc)} {acc:>4.0%}")

    print()
    print("=" * 60)
    overall = profile.overall_accuracy()
    recent = profile.recent_accuracy(n=window)
    print(f"  Final read rate: {overall:.0%} overall, {recent:.0%} recent.")
    print(f"  Subject defaults to {profile.dominant_choice()}.")
    weak = profile.weakest_categories(top=3)
    if weak:
        readable = ", ".join(f"{cat} ({acc:.0%})" for cat, acc, _ in weak)
        print(f"  Most transparent domains: {readable}.")
    print()
    print("  " + profile.oracle_context())
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="Watch the Nemesis oracle learn to read a player.")
    ap.add_argument("--player", choices=list(PLAYERS), default="coward",
                    help="which hidden decision policy the oracle must crack")
    ap.add_argument("--rounds", type=int, default=160, help="number of decisions to observe")
    ap.add_argument("--noise", type=float, default=0.12,
                    help="fraction of random (off-pattern) choices (0..1)")
    ap.add_argument("--seed", type=int, default=None, help="RNG seed for reproducibility")
    args = ap.parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    run_demo(args.player, args.rounds, args.noise)


if __name__ == "__main__":
    main()
