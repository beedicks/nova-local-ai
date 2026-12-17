"""Terminal output: clear, colored, easy to scan (v0.5 printed raw debug text)."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()


def banner(mode: str, model: str) -> None:
    """Startup header showing the input mode and the model in use."""
    title = Text("NOVA", style="bold cyan")
    title.append("  Neural Operational Virtual Assistant", style="dim")
    body = (f"Mode: [bold]{mode}[/]    Model: [bold]{model}[/]\n"
            "Commands: [cyan]remember[/] <fact>, [cyan]forget[/] <topic>, "
            "[cyan]new chat[/], [cyan]text mode[/], [cyan]voice mode[/], [cyan]exit[/]")
    console.print(Panel(body, title=title, border_style="cyan"))


def user(text: str) -> None:
    console.print(f"[bold green]You:[/] {text}")


def nova(text: str) -> None:
    console.print(f"[bold cyan]NOVA:[/] {text}\n")


def info(text: str) -> None:
    console.print(f"[dim]{text}[/]")


def error(text: str) -> None:
    console.print(f"[bold red]Error:[/] {text}")


def thinking():
    """Spinner shown while the model works, e.g. ``with thinking(): ...``."""
    return console.status("[cyan]Thinking...[/]", spinner="dots")


def ask(prompt: str = "You") -> str:
    """Read one line of typed input."""
    return console.input(f"[bold green]{prompt}:[/] ")
