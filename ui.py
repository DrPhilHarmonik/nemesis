import time

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

console = Console()


def slow_print(text: str, style: str = "bold red", delay: float = 0.022):
    for char in text:
        console.print(char, style=style, end="", highlight=False)
        time.sleep(delay)
    console.print()


def oracle_speak(text: str):
    console.print()
    slow_print(f'  "{text}"', style="bold red", delay=0.018)
    console.print()


def section(title: str = ""):
    console.print(Rule(title, style="dim red"))


def render_status(q_num: int, total_q: int, oracle_acc: float, survival: int, run: int):
    corruption = int(oracle_acc * 100)
    bar_len = 24
    filled = int(bar_len * oracle_acc)
    bar = "[bold red]" + "█" * filled + "[/bold red]" + "[dim]" + "░" * (bar_len - filled) + "[/dim]"

    line = (
        f"[dim]Run [bold]{run}[/bold]  |  Q [bold]{q_num}/{total_q}[/bold]  |  "
        f"Corruption: {bar} [bold red]{corruption}%[/bold red]  |  "
        f"Survival: [bold green]{survival}[/bold green][/dim]"
    )
    console.print(Panel(line, style="dim", padding=(0, 1)))


def render_scenario(scenario: dict):
    section()
    console.print()
    console.print(f"  [bold white]{scenario['text']}[/bold white]")
    console.print()
    for letter, text in scenario["choices"].items():
        console.print(f"  [bold cyan]\\[{letter}][/bold cyan]  {text}")
    console.print()


def render_reveal(player_choice: str, oracle_pred: str | None, was_hit: bool, confidence: float):
    section()
    console.print()
    console.print(Text(f"  You chose:        {player_choice}", style="bold white"))

    if oracle_pred:
        if was_hit:
            pred_line = Text(f"  Oracle predicted: {oracle_pred}   <- CORRECT", style="bold red")
        else:
            pred_line = Text(f"  Oracle predicted: {oracle_pred}   <- WRONG", style="bold green")
        console.print(pred_line)
        if confidence > 0:
            console.print(f"  [dim]Confidence was: {confidence:.0%}[/dim]")
    else:
        console.print("  [dim]Oracle is still learning your pattern...[/dim]")
    console.print()


def render_scoreboard(profile):
    data = profile.data
    table = Table(title="NEMESIS -- PERMANENT RECORD", box=box.SIMPLE, style="dim red")
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="bold red")

    table.add_row("Total runs", str(data["runs"]))
    table.add_row("Wins", str(data.get("wins", 0)))
    table.add_row("Total decisions", str(data["total"]))
    table.add_row("Oracle accuracy", f"{profile.overall_accuracy():.0%}")
    table.add_row("Recent accuracy", f"{profile.recent_accuracy():.0%}")
    table.add_row("Best survival score", str(data["best_survival"]))
    table.add_row("Next run threshold", f"{data.get('win_threshold', 0.75):.0%}")

    weak = profile.weakest_categories()
    if weak:
        weak_str = ", ".join(f"{category} ({accuracy:.0%})" for category, accuracy, _ in weak)
        table.add_row("Your weak domains", weak_str)

    console.print(table)


def render_profile(text: str):
    console.print()
    console.print(
        Panel(
            f"[italic dim red]{text}[/italic dim red]",
            title="[bold red]NEMESIS ASSESSMENT[/bold red]",
            style="dim red",
            padding=(1, 2),
        )
    )
