#!/usr/bin/env python3
"""
NEMESIS -- An Oracle that learns to hunt you.
Each run it studies your decisions. Each run it gets closer.
"""

import argparse
import random
import shutil
import sys

from game_state import ORACLE_WIN_RECENT, WIN_QUESTIONS, load_base_scenarios, pick_scenario
from oracle import Oracle
from profiler import BASE_DIR, DATA_DIR, PlayerProfile
from ui import console, oracle_speak, render_profile, render_reveal, render_scenario, render_scoreboard, render_status
from rich.panel import Panel
from rich.prompt import Prompt


def run_game(data_dir: Path | None = None):
    console.clear()
    console.print(Panel(
        "[bold red]N  E  M  E  S  I  S[/bold red]\n[dim]The Oracle That Learns To Hunt You[/dim]",
        style="red",
        padding=(1, 4),
    ))
    console.print()

    profile = PlayerProfile(data_dir=data_dir) if data_dir else PlayerProfile()
    profile.start_run()
    run_num = profile.data["runs"]
    oracle = Oracle()

    console.print("[dim]Loading Oracle...[/dim]", end="\r")
    oracle_speak(oracle.intro(profile, run_num))

    if not oracle.available:
        console.print("[dim](Oracle running in offline mode -- predictions only)[/dim]\n")

    win_thresh_pct = int(profile.win_threshold * 100)
    console.print(
        f"[dim]Survive [bold]{WIN_QUESTIONS}[/bold] questions. "
        f"Oracle wins if it reads you [bold]{win_thresh_pct}%[/bold]+ over {ORACLE_WIN_RECENT} questions.[/dim]\n"
    )
    Prompt.ask("[dim]Press Enter to begin[/dim]", default="")

    global _profile_ref, _used_ids_ref
    base_scenarios = load_base_scenarios()
    used_ids: set[str] = profile.last_run_scenario_ids()
    _profile_ref = profile
    _used_ids_ref = used_ids
    survival_score = 0
    recent_texts: list[str] = []
    run_start_idx = len(profile.data["history"])  # win condition scoped to this run only

    for q_num in range(1, WIN_QUESTIONS + 1):
        scenario = pick_scenario(base_scenarios, used_ids, profile, q_num, oracle,
                                 recent_texts=recent_texts)
        used_ids.add(scenario["id"])
        profile.save_run_scenarios(used_ids)
        recent_texts.append(scenario["text"])
        if len(recent_texts) > 5:
            recent_texts.pop(0)

        category = scenario["category"]
        stakes = scenario["stakes"]
        pressure = scenario["pressure"]

        # Shuffle display order so the Oracle learns moral tendencies, not letter habits.
        canonical_keys = list(scenario["choices"].keys())       # ["A", "B", "C"]
        display_keys   = canonical_keys.copy()
        random.shuffle(display_keys)
        # display_map[display_letter] = canonical_letter
        display_map = {display_keys[i]: canonical_keys[i] for i in range(len(canonical_keys))}
        shuffled_scenario = dict(scenario)
        shuffled_scenario["choices"] = {
            display_keys[i]: scenario["choices"][canonical_keys[i]]
            for i in range(len(canonical_keys))
        }

        oracle_pred, confidence = profile.predict(category, stakes, pressure)

        console.clear()
        render_status(q_num, WIN_QUESTIONS, profile.run_accuracy(run_start_idx), survival_score, run_num)
        render_scenario(shuffled_scenario)

        if oracle_pred and confidence > 0:
            # Translate canonical prediction to display letter for the confidence bar
            canon_to_display = {v: k for k, v in display_map.items()}
            display_pred = canon_to_display.get(oracle_pred, oracle_pred)
            bar_len = 12
            filled = int(bar_len * confidence)
            bar = "█" * filled + "░" * (bar_len - filled)
            console.print(f"  [bold red]Oracle confidence: [{bar}] {confidence:.0%}[/bold red]\n")
        else:
            display_pred = None

        display_choice = ""
        while display_choice not in ("A", "B", "C"):
            raw = Prompt.ask("  [bold white]Your choice[/bold white] (A/B/C)")
            display_choice = raw.strip().upper()

        # Map the player's display choice back to canonical before recording
        canonical_choice = display_map[display_choice]
        was_hit = oracle_pred is not None and canonical_choice == oracle_pred
        if not was_hit:
            survival_score += 1

        profile.record(category, stakes, pressure, canonical_choice, oracle_pred, was_hit)

        render_reveal(display_choice, display_pred, was_hit, confidence)
        oracle_speak(oracle.reaction(was_hit, profile, category, canonical_choice, oracle_pred))

        run_qs = len(profile.data["history"]) - run_start_idx
        if run_qs >= ORACLE_WIN_RECENT:
            if profile.run_accuracy(run_start_idx, ORACLE_WIN_RECENT) >= profile.win_threshold:
                console.print(Panel("[bold red]PROFILE COMPLETE[/bold red]", style="red"))
                oracle_speak(oracle.closing(profile, player_won=False))
                profile.end_run(survival_score, player_won=False)
                profile.save_run_scenarios(used_ids)
                _finalize_run(oracle, profile)
                return

        Prompt.ask("[dim]  Press Enter[/dim]", default="")

    console.clear()
    console.print(Panel("[bold green]YOU SURVIVED[/bold green]", style="green"))
    oracle_speak(oracle.closing(profile, player_won=True))
    profile.end_run(survival_score, player_won=True)
    profile.save_run_scenarios(used_ids)
    _finalize_run(oracle, profile)


def _finalize_run(oracle, profile):
    console.print()
    render_scoreboard(profile)
    if len(profile.data["history"]) >= 5:
        console.print("[dim]  Analyzing subject...[/dim]", end="\r")
        reading = oracle.profile_reading(profile)
        if reading:
            profile.update_psychological_profile(reading)
            render_profile(reading)


def resolve_data_dir(profile_name: str | None) -> Path:
    if profile_name:
        return BASE_DIR / profile_name
    return DATA_DIR


def reset_profile(data_dir: Path):
    if not data_dir.exists():
        console.print("[dim]No profile found at that path. Nothing to reset.[/dim]")
        return
    confirm = Prompt.ask(
        "[bold red]This will erase all runs, history, and Oracle data. Type YES to confirm[/bold red]"
    )
    if confirm.strip() == "YES":
        shutil.rmtree(data_dir)
        console.print("[dim]Profile erased. The Oracle has forgotten you. For now.[/dim]")
    else:
        console.print("[dim]Reset cancelled.[/dim]")


def list_profiles():
    from rich.table import Table
    from rich import box

    profiles = []

    # Default profile: files live directly in BASE_DIR
    if (BASE_DIR / "profile.json").exists():
        profiles.append(("default", BASE_DIR))

    # Named profiles: subdirectories of BASE_DIR
    if BASE_DIR.exists():
        for entry in sorted(BASE_DIR.iterdir()):
            if entry.is_dir() and (entry / "profile.json").exists():
                profiles.append((entry.name, entry))

    if not profiles:
        console.print("[dim]No profiles found.[/dim]")
        return

    table = Table(title="NEMESIS PROFILES", box=box.SIMPLE, style="dim red")
    table.add_column("Profile", style="bold white")
    table.add_column("Runs", style="bold red")
    table.add_column("Wins", style="bold red")
    table.add_column("Oracle accuracy", style="bold red")
    table.add_column("Win threshold", style="bold red")

    for name, path in profiles:
        import json as _json
        data = _json.loads((path / "profile.json").read_text())
        total = data.get("total", 0)
        hits = data.get("oracle_hits", 0)
        acc = f"{hits/total:.0%}" if total else "n/a"
        table.add_row(
            name,
            str(data.get("runs", 0)),
            str(data.get("wins", 0)),
            acc,
            f"{data.get('win_threshold', 0.75):.0%}",
        )

    console.print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NEMESIS")
    parser.add_argument("--profile", metavar="NAME", help="Use a named profile (default: unnamed)")
    parser.add_argument("--reset", action="store_true", help="Erase profile data and start fresh")
    parser.add_argument("--list-profiles", action="store_true", help="List all saved profiles")
    args = parser.parse_args()

    if args.list_profiles:
        list_profiles()
        sys.exit(0)

    data_dir = resolve_data_dir(args.profile)

    if args.reset:
        reset_profile(data_dir)
        sys.exit(0)

    _profile_ref = None
    _used_ids_ref = None
    try:
        run_game(data_dir=data_dir if args.profile else None)
    except KeyboardInterrupt:
        if _profile_ref is not None and _used_ids_ref is not None:
            _profile_ref.save_run_scenarios(_used_ids_ref)
        console.print("\n\n[dim red]You can run, but I have already started building your profile.[/dim red]\n")
        sys.exit(0)
